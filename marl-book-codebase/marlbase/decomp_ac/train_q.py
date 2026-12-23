from collections import namedtuple
from pathlib import Path
import shutil

from einops import rearrange
from gymnasium.spaces import flatdim
import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
from omegaconf import DictConfig
import torch

from marlbase.utils.register_rewards import RewardRegistry
from marlbase.utils.transfer import load_transferable_backbone, save_transferable_backbone
from marlbase.utils.video import VideoRecorder


DQNBatch = namedtuple(
    "DQNBatch",
    [
        "obss",
        "next_obss",
        "actions",
        "rewards",
        "dones",
        "filled",
        "action_masks",
        "next_action_masks",
    ],
    defaults=[None, None],
)


class TransitionReplayBuffer:
    """Flat circular replay buffer storing valid (filled == 1) transitions."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        n_agents: int,
        n_channels: int,
        num_actions: int | None,
        device,
    ):
        self.capacity = int(capacity)
        self.device = device
        self.ptr = 0
        self.size = 0

        self.obss = torch.zeros(self.capacity, obs_dim, device=device, dtype=torch.float32)
        self.next_obss = torch.zeros(self.capacity, obs_dim, device=device, dtype=torch.float32)
        self.actions = torch.zeros(self.capacity, n_agents, device=device, dtype=torch.long)
        self.rewards = torch.zeros(self.capacity, n_agents, n_channels, device=device, dtype=torch.float32)
        self.dones = torch.zeros(self.capacity, device=device, dtype=torch.bool)

        if num_actions is not None:
            self.action_masks = torch.ones(
                self.capacity, n_agents, num_actions, device=device, dtype=torch.float32
            )
            self.next_action_masks = torch.ones(
                self.capacity, n_agents, num_actions, device=device, dtype=torch.float32
            )
        else:
            self.action_masks = None
            self.next_action_masks = None

    def __len__(self):
        return self.size

    @torch.no_grad()
    def add_rollout(
        self,
        obs,          # (T+1, B, obs_dim)
        actions,      # (T, B, N)
        rewards,      # (T, B, N, M)
        dones,        # (T+1, B)
        filled,       # (T, B)
        action_masks=None,  # (T+1, B, N, A) or None
    ):
        valid = filled.bool()
        n_new = int(valid.sum().item())
        if n_new == 0:
            return 0

        obs_t = obs[:-1][valid].to(self.device)
        obs_tp1 = obs[1:][valid].to(self.device)
        act_t = actions[valid].to(self.device)
        rew_t = rewards[valid].to(self.device)
        done_t = dones[1:][valid].to(self.device)

        if action_masks is not None and self.action_masks is not None:
            mask_t = action_masks[:-1][valid].to(self.device)
            mask_tp1 = action_masks[1:][valid].to(self.device)
        else:
            mask_t, mask_tp1 = None, None

        # Handle wrap-around cleanly in at most two slices
        end = self.ptr + n_new
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obss[sl] = obs_t
            self.next_obss[sl] = obs_tp1
            self.actions[sl] = act_t
            self.rewards[sl] = rew_t
            self.dones[sl] = done_t
            if mask_t is not None:
                self.action_masks[sl] = mask_t
                self.next_action_masks[sl] = mask_tp1
        else:
            # If n_new > capacity, keep only the most recent `capacity` transitions
            if n_new >= self.capacity:
                obs_t = obs_t[-self.capacity :]
                obs_tp1 = obs_tp1[-self.capacity :]
                act_t = act_t[-self.capacity :]
                rew_t = rew_t[-self.capacity :]
                done_t = done_t[-self.capacity :]
                if mask_t is not None:
                    mask_t = mask_t[-self.capacity :]
                    mask_tp1 = mask_tp1[-self.capacity :]
                self.obss[:] = obs_t
                self.next_obss[:] = obs_tp1
                self.actions[:] = act_t
                self.rewards[:] = rew_t
                self.dones[:] = done_t
                if mask_t is not None:
                    self.action_masks[:] = mask_t
                    self.next_action_masks[:] = mask_tp1
                self.ptr = 0
                self.size = self.capacity
                return n_new

            first = self.capacity - self.ptr
            rest = n_new - first
            self.obss[self.ptr :] = obs_t[:first]
            self.next_obss[self.ptr :] = obs_tp1[:first]
            self.actions[self.ptr :] = act_t[:first]
            self.rewards[self.ptr :] = rew_t[:first]
            self.dones[self.ptr :] = done_t[:first]

            self.obss[:rest] = obs_t[first:]
            self.next_obss[:rest] = obs_tp1[first:]
            self.actions[:rest] = act_t[first:]
            self.rewards[:rest] = rew_t[first:]
            self.dones[:rest] = done_t[first:]

            if mask_t is not None:
                self.action_masks[self.ptr :] = mask_t[:first]
                self.next_action_masks[self.ptr :] = mask_tp1[:first]
                self.action_masks[:rest] = mask_t[first:]
                self.next_action_masks[:rest] = mask_tp1[first:]

        self.ptr = (self.ptr + n_new) % self.capacity
        self.size = min(self.capacity, self.size + n_new)
        return n_new

    def sample(self, batch_size: int) -> DQNBatch:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        filled = torch.ones(1, batch_size, device=self.device, dtype=torch.float32)

        return DQNBatch(
            obss=self.obss[idx].unsqueeze(0),
            next_obss=self.next_obss[idx].unsqueeze(0),
            actions=self.actions[idx].unsqueeze(0),
            rewards=self.rewards[idx].unsqueeze(0),
            dones=self.dones[idx].unsqueeze(0),
            filled=filled,
            action_masks=self.action_masks[idx].unsqueeze(0) if self.action_masks is not None else None,
            next_action_masks=self.next_action_masks[idx].unsqueeze(0) if self.next_action_masks is not None else None,
        )


def _log_progress(infos, step, updates, logger):
    infos.append({"updates": updates, "environment_steps": step})
    logger.log_metrics(infos)


def _collect_trajectories(
    envs, model, max_ep_length, parallel_envs, n_agents, device, use_proper_termination
):
    running = torch.ones(parallel_envs, device=device, dtype=torch.bool)
    obss, info = envs.reset()
    obss = [torch.tensor(o, dtype=torch.float32, device=device) for o in obss]
    parallel_envs = envs.observation_space[0].shape[0]
    obs_dim = flatdim(envs.single_observation_space)
    num_actions = max(action_space.n for action_space in envs.single_action_space)
    n_reward_channels = model.n_reward_channels

    batch_obs = torch.zeros(max_ep_length + 1, parallel_envs, obs_dim, device=device)
    batch_done = torch.zeros(max_ep_length + 1, parallel_envs, device=device, dtype=torch.bool)
    batch_act = torch.zeros(max_ep_length, parallel_envs, n_agents, device=device, dtype=torch.long)
    batch_rew = torch.zeros(max_ep_length, parallel_envs, n_agents, n_reward_channels, device=device)
    batch_filled = torch.zeros(max_ep_length, parallel_envs, device=device)
    env_decomposed_returns = torch.zeros(parallel_envs, n_agents, n_reward_channels, device=device)

    t = 0
    infos = []

    if "action_mask" in info:
        batch_action_masks = torch.ones(max_ep_length + 1, parallel_envs, n_agents, num_actions, device=device)
        mask = np.stack(info["action_mask"], dtype=np.float32)
        action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
        batch_action_masks[0] = action_mask
        action_mask = action_mask.swapaxes(0, 1)
    else:
        batch_action_masks, action_mask = None, None

    batch_obs[0] = torch.cat(obss, dim=-1)
    hiddens = model.init_actor_hiddens(parallel_envs)

    while running.any() and t < max_ep_length:
        with torch.no_grad():
            act_output = model.act(obss, hiddens, action_mask=action_mask)
            actions, hiddens = act_output[0], act_output[1]

        # Support both (N, B) and (N, B, 1) action shapes safely
        actions_nb = actions.squeeze(-1) if actions.ndim == 3 else actions
        next_obss, rewards, done, truncated, info = envs.step(actions_nb.tolist())
        next_obss = [torch.tensor(o, dtype=torch.float32, device=device) for o in next_obss]

        done = torch.tensor(done, dtype=torch.bool, device=device)
        truncated = torch.tensor(truncated, dtype=torch.bool, device=device)
        if not use_proper_termination:
            done = torch.logical_or(done, truncated)

        rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        if rewards_tensor.ndim == 2:
            rewards_tensor = rewards_tensor.unsqueeze(0)

        batch_obs[t + 1, running, :] = torch.cat(next_obss, dim=1)[running]
        batch_act[t, running] = actions_nb.transpose(0, 1)[running]
        batch_done[t + 1, running] = done[running]
        batch_rew[t, running] = rewards_tensor[running]
        batch_filled[t, running] = 1.0
        env_decomposed_returns[running] += rewards_tensor[running]

        if "action_mask" in info:
            mask = np.stack(info["action_mask"], dtype=np.float32)
            action_mask = torch.tensor(mask, dtype=torch.float32, device=device)
            batch_action_masks[t + 1, running] = action_mask[running]
            action_mask = action_mask.swapaxes(0, 1)

        if done.any():
            for i, d in enumerate(done):
                if d and running[i]:
                    ep_info = {}
                    if "final_info" in info and info["final_info"][i] is not None:
                        for k, v in info["final_info"][i].items():
                            if isinstance(v, (int, float, np.integer, np.floating)):
                                ep_info[k] = float(v)

                    agent_ch_returns = env_decomposed_returns[i].detach().cpu().numpy()
                    ep_info["episode_returns"] = float(agent_ch_returns.sum())

                    infos.append(ep_info)
                    env_decomposed_returns[i].zero_()
                    running[i] = False

        t += 1
        obss = next_obss

    return t, (batch_obs, batch_act, batch_rew, batch_done, batch_filled, batch_action_masks), infos


@torch.no_grad()
def _evaluate_greedy(eval_env, model, max_ep_length, n_episodes, device):
    """Runs greedy evaluation episodes (epsilon = 0) and returns summary metrics."""
    if n_episodes <= 0:
        return []

    was_training = model.training
    model.eval()
    eval_infos = []

    for _ in range(n_episodes):
        obss, info = eval_env.reset()
        hiddens = model.init_actor_hiddens(1)
        action_mask = (
            torch.tensor(info["action_mask"], dtype=torch.float32, device=device)
            if "action_mask" in info
            else None
        )
        ep_return = 0.0
        for _ in range(max_ep_length):
            obs_t = torch.as_tensor(np.array(obss), dtype=torch.float32, device=device).unsqueeze(1)
            actions, hiddens, _ = model.act(obs_t, hiddens, action_mask=action_mask, evaluation=True)
            obss, rewards, done, truncated, info = eval_env.step([a.item() for a in actions])
            ep_return += float(np.sum(rewards))
            if "action_mask" in info:
                action_mask = torch.tensor(info["action_mask"], dtype=torch.float32, device=device)
            if done or truncated:
                break

        ep_dict = {"eval_episode_returns": ep_return}
        for k, v in info.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                ep_dict[f"eval_{k}"] = float(v)
        eval_infos.append(ep_dict)

    if was_training:
        model.train()
    return eval_infos


def record_episodes(env, model, n_timesteps, path, device):
    """Renders evaluation episodes and writes out a video file."""
    recorder = VideoRecorder()
    done = True

    for _ in range(n_timesteps):
        if done:
            obss, info = env.reset()
            hiddens = model.init_actor_hiddens(1)
            if "action_mask" in info:
                action_mask = torch.tensor(info["action_mask"], dtype=torch.float32, device=device)
            else:
                action_mask = None
            done = False
        else:
            with torch.no_grad():
                obss = torch.as_tensor(np.array(obss), dtype=torch.float32, device=device).unsqueeze(1)
                act_output = model.act(obss, hiddens, action_mask, evaluation=True)
                actions, hiddens = act_output[0], act_output[1]
                obss, _, done, truncated, info = env.step([a.item() for a in actions])
                if "action_mask" in info:
                    action_mask = torch.tensor(info["action_mask"], dtype=torch.float32, device=device)
            done = done or truncated
        recorder.record_frame(env)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    recorder.save(path)


def main(envs, eval_env, logger, time_limit, **cfg):
    """Off-policy training routine for Channel-DQN (HystereticDQNNetwork)."""
    cfg = DictConfig(cfg)
    device = cfg.model.device

    # 1. Runtime output paths inside the Hydra run directory
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    orig_cwd = Path(hydra.utils.get_original_cwd())

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    video_dir = run_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    registry_path = run_dir / "reward_registry.json"
    coord_detector_path = run_dir / "coord_detector.pt"

    eval_interval = getattr(cfg, "eval_interval", 0) or 0
    save_interval = getattr(cfg, "save_interval", 0) or 0
    video_interval = getattr(cfg, "video_interval", 0) or 0
    eval_episodes = getattr(cfg, "eval_episodes", 10)

    # Off-policy replay hyperparameters
    buffer_size = getattr(cfg, "buffer_size", 100_000)
    batch_size = getattr(cfg, "batch_size", 128)
    training_start = getattr(cfg, "training_start", max(batch_size, 1000))
    parallel_envs = envs.observation_space[0].shape[0]
    utd_ratio = getattr(cfg, "utd_ratio", 1.0 / parallel_envs)  # ~1 grad step per parallel rollout step

    # 2. Reward Registry & Pretrained Backbone Resolution
    registry = RewardRegistry(max_channels=getattr(cfg, "max_channels", 32))
    pretrained_backbone = cfg.get("pretrained_backbone", None)

    if pretrained_backbone is not None:
        pretrained_path = Path(pretrained_backbone)
        if not pretrained_path.is_absolute():
            pretrained_path = orig_cwd / pretrained_path

        source_registry_path = pretrained_path / "reward_registry.json"
        source_detector_path = pretrained_path / "coord_detector.pt"
        source_backbone_path = pretrained_path / "checkpoints" / "backbone_final.pt"

        if source_registry_path.exists():
            registry.load(str(source_registry_path))
            print(f"[Transfer] Paired with source registry: {source_registry_path}", flush=True)
        else:
            print(f"[Transfer] Warning: No registry found at {source_registry_path}. Fresh mapping.", flush=True)
    else:
        print("[Setup] Training from scratch: Initializing fresh RewardRegistry (slots 0..N-1).", flush=True)

    # 3. Channel Detection & Model Initialization
    env_unwrapped = eval_env.unwrapped
    channel_names = getattr(env_unwrapped, "channel_names", None) or getattr(
        env_unwrapped, "REWARD_CHANNELS", None
    )
    if channel_names is None:
        n_channels = getattr(env_unwrapped, "num_reward_channels", getattr(cfg, "n_reward_channels", 4))
        channel_names = [f"channel_{i}" for i in range(n_channels)]
        print(f"[Setup] Found no channel names! Created {len(channel_names)} channels: {channel_names}", flush=True)
    else:
        print(f"[Setup] Detected {len(channel_names)} semantic channels: {channel_names}", flush=True)

    active_indices = registry.get_or_register(channel_names)
    active_indices_tensor = torch.tensor(active_indices, dtype=torch.long, device=device)
    registry.save(str(registry_path))

    model = hydra.utils.instantiate(
        cfg.model,
        envs.single_observation_space,
        envs.single_action_space,
        cfg,
    )

    if pretrained_backbone is not None:
        load_transferable_backbone(model, str(source_backbone_path), device)

    model.set_active_channels(active_indices_tensor, channel_names=channel_names)
    model.soft_update(1.0)

    if pretrained_backbone is not None:
        if source_detector_path.exists():
            model.coord_detector.load(str(source_detector_path))
            print(f"[Transfer] Loaded CoordinationDetector from {source_detector_path}", flush=True)
            print(f"[Transfer] Seeded scores: {model.coord_detector.get_scores_dict()}", flush=True)
        else:
            print(f"[Transfer] Note: No detector found at {source_detector_path}. Fresh detector.", flush=True)

    logger.watch(model)

    # 4. Replay Buffer Initialization
    obs_dim = flatdim(envs.single_observation_space)
    num_actions = max(action_space.n for action_space in envs.single_action_space)
    _, init_info = envs.reset()
    has_action_mask = "action_mask" in init_info

    replay_buffer = TransitionReplayBuffer(
        capacity=buffer_size,
        obs_dim=obs_dim,
        n_agents=model.n_agents,
        n_channels=model.n_reward_channels,
        num_actions=num_actions if has_action_mask else None,
        device=device,
    )

    def save_checkpoint(tag: str):
        torch.save(model.state_dict(), str(checkpoint_dir / f"full_model_{tag}.pt"))
        save_transferable_backbone(model, str(checkpoint_dir / f"backbone_{tag}.pt"))
        registry.save(str(registry_path))
        model.coord_detector.save(str(coord_detector_path))

    def save_video(filename: str):
        model.eval()
        record_episodes(eval_env, model, cfg.video_frames, str(video_dir / filename), device)
        model.train()

    # 5. Training Loop
    step = 0
    updates = 0
    last_eval = 0
    last_save = 0
    last_video = 0
    accumulated_infos = []

    if video_interval > 0:
        save_video("step-0.mp4")

    model.train()
    while step < cfg.total_steps:
        _, rollout, rollout_infos = _collect_trajectories(
            envs,
            model,
            time_limit,
            parallel_envs,
            model.n_agents,
            device,
            cfg.use_proper_termination,
        )
        batch_obs, batch_act, batch_rew, batch_done, batch_filled, batch_action_masks = rollout

        # Update CoordinationDetector strictly once on newly collected transitions
        model.record_detector(batch_rew, batch_filled)

        n_new = replay_buffer.add_rollout(
            batch_obs, batch_act, batch_rew, batch_done, batch_filled, batch_action_masks
        )
        step += n_new
        accumulated_infos.extend(rollout_infos)

        # Off-policy updates once buffer has enough transitions
        if len(replay_buffer) >= training_start:
            n_grad_steps = max(1, round(n_new * utd_ratio))
            for _ in range(n_grad_steps):
                dqn_batch = replay_buffer.sample(batch_size)
                metrics = model.update(dqn_batch, step, update_detector=False)
                updates += 1
            accumulated_infos.append(metrics)

        if eval_interval > 0 and (step - last_eval) >= eval_interval:
            if eval_episodes > 0:
                accumulated_infos.extend(
                    _evaluate_greedy(eval_env, model, time_limit, eval_episodes, device)
                )
            _log_progress(accumulated_infos, step, updates, logger)
            accumulated_infos = []
            last_eval = step

        if save_interval > 0 and (step - last_save) >= save_interval:
            save_checkpoint(f"s{step}")
            last_save = step

        if video_interval > 0 and (step - last_video) >= video_interval:
            save_video(f"step-{step}.mp4")
            last_video = step

    # 6. Final Checkpoint & Video
    save_checkpoint("final")

    if video_interval > 0:
        latest_video = video_dir / f"step-{last_video}.mp4"
        if last_video == step and latest_video.exists():
            shutil.copyfile(latest_video, video_dir / "step-final.mp4")
        else:
            save_video("step-final.mp4")

    envs.close()
    if hasattr(eval_env, "close"):
        eval_env.close()