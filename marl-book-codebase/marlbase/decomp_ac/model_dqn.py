import copy
import math
from einops import rearrange
from gymnasium.spaces import flatdim
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch import optim

from marlbase.utils.standardise_stream import RunningMeanStd
from marlbase.utils.detectors import CoordinationDetector, DummyDetector


def _split_batch(splits):
    def thunk(batch):
        return torch.split(batch, splits, dim=-1)
    return thunk


class _MLPChannelBranch(nn.Module):
    """2-layer ReLU DQN trunk with per-channel linear readout slots."""
    def __init__(self, in_dim, n_actions, max_channels=32, hidden_dim=128):
        super().__init__()
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head_weight = nn.Embedding(max_channels, n_actions * hidden_dim)
        self.head_bias = nn.Embedding(max_channels, n_actions)
        self._reset_parameters()

    def _reset_parameters(self):
        gain = math.sqrt(2.0)
        for m in self.trunk:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head_weight.weight, gain=1.0)
        nn.init.zeros_(self.head_bias.weight)

    def forward(self, x, active_indices):
        # x: (*batch, in_dim) -> (*batch, M, n_actions)
        orig_shape = x.shape[:-1]
        z = self.trunk(x.reshape(-1, x.shape[-1]))  # (B_flat, hidden_dim)

        M = active_indices.shape[0]
        w = self.head_weight(active_indices).view(M, self.n_actions, self.hidden_dim)
        b = self.head_bias(active_indices)  # (M, n_actions)

        q = torch.einsum("bd,mad->bma", z, w) + b.unsqueeze(0)
        return q.reshape(*orig_shape, M, self.n_actions)


class ChannelDQN(nn.Module):
    """
    Simple DQN-style multi-agent Q-network with decomposed channel slots.
    Output shape: (*batch, n_agents, M_active, max_act_dim).
    """
    def __init__(
        self,
        obs_dims,
        act_dims,
        max_channels=32,
        hidden_dim=128,
        parameter_sharing=True,
    ):
        super().__init__()
        self.n_agents = len(obs_dims)
        self.obs_dims = list(obs_dims)
        self.act_dims = list(act_dims)
        self.max_act_dim = max(self.act_dims)
        self.max_channels = max_channels

        homogeneous = (len(set(self.obs_dims)) == 1) and (len(set(self.act_dims)) == 1)
        self.parameter_sharing = parameter_sharing and homogeneous

        if self.parameter_sharing:
            # Shared MLP conditioned on [obs_i, one_hot(agent_i)]
            self.shared_net = _MLPChannelBranch(
                self.obs_dims[0] + self.n_agents,
                self.act_dims[0],
                max_channels=max_channels,
                hidden_dim=hidden_dim,
            )
            self.register_buffer("agent_ids", torch.eye(self.n_agents))
        else:
            self.branches = nn.ModuleList(
                [
                    _MLPChannelBranch(
                        self.obs_dims[i],
                        self.act_dims[i],
                        max_channels=max_channels,
                        hidden_dim=hidden_dim,
                    )
                    for i in range(self.n_agents)
                ]
            )

        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.to(
            device=self.active_indices.device, dtype=torch.long
        )

    def forward(self, obs_inputs):
        # obs_inputs: sequence of n_agents tensors, each (*batch, obs_dim_i)

        obs_inputs = list(obs_inputs)

        if self.parameter_sharing:
            obs_stacked = torch.stack(obs_inputs, dim=-2)  # (*batch, N, obs_dim)
            ids = self.agent_ids.view(*([1] * (obs_stacked.ndim - 2)), self.n_agents, self.n_agents)
            ids = ids.expand(*obs_stacked.shape[:-1], self.n_agents)
            x = torch.cat([obs_stacked, ids], dim=-1)      # (*batch, N, obs_dim + N)
            return self.shared_net(x, self.active_indices)  # (*batch, N, M, A)

        q_agents = []
        for i, obs_i in enumerate(obs_inputs):
            q_i = self.branches[i](obs_i, self.active_indices)  # (*batch, M, A_i)
            if self.act_dims[i] < self.max_act_dim:
                q_i = F.pad(q_i, (0, self.max_act_dim - self.act_dims[i]), value=0.0)
            q_agents.append(q_i)
        return torch.stack(q_agents, dim=-3)  # (*batch, N, M, A_max)


class HystereticDQNNetwork(nn.Module):
    """
    Off-policy Hysteretic Double-DQN with Decomposed Reward Channels.
    Uses epsilon-greedy exploration and CoordinationDetector-weighted TD loss.
    """
    def __init__(
        self,
        obs_space,
        action_space,
        cfg,
        actor,
        critic,
        device,
        **kwargs,
    ):
        super().__init__()
        self.device = device
        self.cfg = cfg
        self.gamma = cfg.gamma
        self.grad_clip = cfg.grad_clip
        self.optimism_alpha = getattr(cfg, "optimism_alpha", 0.1)
        self.target_update_interval_or_tau = getattr(cfg, "target_update_interval_or_tau", 0.005)
        self.max_channels = getattr(cfg, "max_channels", 32)
        self.standardise_returns = cfg.standardise_returns

        # Epsilon-greedy schedule (linear decay by step passed to update)
        self.eps_start = getattr(cfg, "eps_start", 1.0)
        self.eps_end = getattr(cfg, "eps_end", 0.05)
        self.eps_decay_steps = getattr(cfg, "eps_decay_steps", 50_000)
        self.epsilon = self.eps_start

        self.n_agents = len(obs_space)
        obs_dims = [flatdim(o) for o in obs_space]
        self.act_dims = [flatdim(a) for a in action_space]
        self.max_act_dim = max(self.act_dims)

        # Late binding in set_active_channels
        self.n_reward_channels = None
        self.channel_names = None
        self.active_channel_indices = None
        self.coord_detector = None
        self.ret_ms = None

        self.register_buffer("basis_coord_scores", torch.zeros(self.max_channels))

        # Simple DQN + Target DQN
        hidden_dim = getattr(cfg, "critic_d_model", None) or (list(actor.layers)[0] if getattr(actor, "layers", None) else 128)
        param_sharing = getattr(actor, "parameter_sharing", True)

        self.q_net = ChannelDQN(
            obs_dims=obs_dims,
            act_dims=self.act_dims,
            max_channels=self.max_channels,
            hidden_dim=hidden_dim,
            parameter_sharing=param_sharing,
        )
        self.target_q_net = copy.deepcopy(self.q_net)
        for p in self.target_q_net.parameters():
            p.requires_grad = False

        self.detector_cls = (
            CoordinationDetector
            if critic.optimistic_targets
            else DummyDetector
        )

        self.soft_update(1.0)
        self.to(device)

        optimizer_cls = getattr(optim, cfg.optimizer) if isinstance(cfg.optimizer, str) else cfg.optimizer
        self.optimizer = optimizer_cls(self.q_net.parameters(), lr=cfg.lr)

        self.split_obs = _split_batch(obs_dims)

    def set_active_channels(self, active_indices: torch.Tensor, channel_names=None, **kwargs):
        self.active_channel_indices = active_indices.to(self.device)
        self.n_reward_channels = len(active_indices)
        self.channel_names = (
            list(channel_names)
            if channel_names is not None
            else [f"channel_{i}" for i in range(self.n_reward_channels)]
        )

        self.q_net.set_active_channels(self.active_channel_indices)
        self.target_q_net.set_active_channels(self.active_channel_indices)

        conf_lambda = getattr(self.cfg, "confidence_lambda", 0.35)
        self.coord_detector = self.detector_cls(
            channel_names=self.channel_names,
            n_agents=self.n_agents,
            confidence_lambda=conf_lambda,
        ).to(self.device)

        if self.standardise_returns:
            self.ret_ms = RunningMeanStd(
                shape=(self.n_agents, self.n_reward_channels), device=self.device
            )

    def init_actor_hiddens(self, batch_size):
        return None

    def _denormalize_q(self, q_vals):
        if not self.standardise_returns:
            return q_vals
        std = torch.sqrt(self.ret_ms.var + 1e-8)
        shape = [1] * (q_vals.ndim - 3) + [self.n_agents, self.n_reward_channels, 1]
        return q_vals * std.view(*shape) + self.ret_ms.mean.view(*shape)

    def _valid_action_mask(self, action_mask, batch_shape, device):
        valid = torch.ones(*batch_shape, self.n_agents, self.max_act_dim, device=device)
        for i, d in enumerate(self.act_dims):
            if d < self.max_act_dim:
                valid[..., i, d:] = 0.0
        if action_mask is not None:
            for i in range(self.n_agents):
                m = action_mask[i][..., : self.act_dims[i]]
                valid[..., i, : self.act_dims[i]] *= m
        return valid

    def _gather_q(self, q_all, actions):
        actions_idx = actions.long()
        if actions_idx.ndim == q_all.ndim - 1 and actions_idx.shape[-1] == 1:
            actions_idx = actions_idx.squeeze(-1)
        idx = actions_idx.unsqueeze(-1).unsqueeze(-1).expand(*q_all.shape[:-1], 1)
        return q_all.gather(dim=-1, index=idx).squeeze(-1)

    @torch.no_grad()
    def act(self, inputs, actor_hiddens, action_mask=None, evaluation=False):
        B = inputs[0].shape[0]
        q_raw = self._denormalize_q(self.q_net(inputs))  # (B, N, M, A)
        q_total = q_raw.sum(dim=-2)                       # (B, N, A)

        valid_mask = self._valid_action_mask(action_mask, (B,), q_total.device)
        q_masked = q_total.masked_fill(valid_mask == 0.0, -1e9)
        greedy_actions = q_masked.argmax(dim=-1)          # (B, N)

        if self.training and not evaluation and self.epsilon > 0.0:
            probs = valid_mask / valid_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            rand_actions = Categorical(probs=probs).sample()
            explore = torch.rand(B, self.n_agents, device=q_total.device) < self.epsilon
            actions = torch.where(explore, rand_actions, greedy_actions)
        else:
            actions = greedy_actions

        dummy_log_probs = torch.zeros(B, self.n_agents, device=q_total.device)
        return actions.transpose(0, 1), actor_hiddens, dummy_log_probs

    def soft_update(self, tau):
        with torch.no_grad():
            for target_param, param in zip(self.target_q_net.parameters(), self.q_net.parameters()):
                target_param.data.copy_((1.0 - tau) * target_param.data + tau * param.data)

    def _extract_transitions(self, batch):
        T, B = batch.rewards.shape[:2]
        if hasattr(batch, "next_obss") and batch.next_obss is not None and batch.obss.shape[0] == T:
            obs_t, obs_tp1 = batch.obss, batch.next_obss
        else:
            obs_t, obs_tp1 = batch.obss[:-1], batch.obss[1:]

        if batch.action_masks is None:
            mask_tp1 = None
        elif hasattr(batch, "next_action_masks") and batch.next_action_masks is not None:
            mask_tp1 = rearrange(batch.next_action_masks, "E B N A -> N E B A")
        elif batch.action_masks.shape[0] == T + 1:
            mask_tp1 = rearrange(batch.action_masks[1:], "E B N A -> N E B A")
        else:
            mask_tp1 = rearrange(batch.action_masks, "E B N A -> N E B A")

        return obs_t, obs_tp1, mask_tp1

    @torch.no_grad()
    def record_detector(self, rewards, filled=None):
        filled_float = filled.float() if filled is not None else None
        coord_scores = self.coord_detector.update(rewards, filled_float)
        self.basis_coord_scores[self.active_channel_indices] = coord_scores.detach()
        return coord_scores

    def update(self, batch, step, update_detector=True):
        T, B = batch.rewards.shape[:2]
        filled_float = batch.filled.float()
        filled_bool = filled_float.bool()

        # Decay epsilon smoothly
        frac = min(1.0, float(step) / max(1.0, float(self.eps_decay_steps)))
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)

        batch_dones = batch.dones.float().unsqueeze(-1).repeat(1, 1, self.n_agents)
        dones_slice = batch_dones[1:] if batch_dones.shape[0] == T + 1 else batch_dones
        non_terminals = (1.0 - dones_slice).unsqueeze(-1)  # (T, B, N, 1)

        obs_t, obs_tp1, mask_tp1 = self._extract_transitions(batch)
        obs_t_split = self.split_obs(obs_t)
        obs_tp1_split = self.split_obs(obs_tp1)

        # 1. Coordination Detector -> alpha^{(m)}
        if update_detector:
            coord_scores = self.record_detector(batch.rewards, filled_float)
        else:
            coord_scores = self.coord_detector.get_scores()

        alpha = 1.0 - coord_scores * (1.0 - self.optimism_alpha)
        alpha_broadcast = alpha.view(1, 1, 1, -1)

        # 2. Double-DQN Target (online net picks coherent argmax action, target net evaluates per channel)
        with torch.no_grad():
            q_next_online_raw = self._denormalize_q(self.q_net(obs_tp1_split))  # (T, B, N, M, A)
            q_next_total = q_next_online_raw.sum(dim=-2)                         # (T, B, N, A)

            valid_tp1 = self._valid_action_mask(mask_tp1, (T, B), q_next_total.device)
            next_actions = q_next_total.masked_fill(valid_tp1 == 0.0, -1e9).argmax(dim=-1)  # (T, B, N)

            q_next_target_raw = self._denormalize_q(self.target_q_net(obs_tp1_split))
            next_v_target_raw = self._gather_q(q_next_target_raw, next_actions)  # (T, B, N, M)

            td_target_raw = batch.rewards + self.gamma * non_terminals * next_v_target_raw

            if self.standardise_returns:
                if filled_bool.all():
                    self.ret_ms.update(td_target_raw)
                elif filled_bool.any():
                    self.ret_ms.update(td_target_raw[filled_bool].unsqueeze(0))
                std = torch.sqrt(self.ret_ms.var + 1e-8)
                td_target = (td_target_raw - self.ret_ms.mean) / std
            else:
                td_target = td_target_raw

        # 3. Hysteretic TD Loss
        q_all = self.q_net(obs_t_split)                 # (T, B, N, M, A)
        q_taken = self._gather_q(q_all, batch.actions)  # (T, B, N, M)

        td_error = td_target.detach() - q_taken
        weights = torch.where(td_error >= 0.0, 1.0, alpha_broadcast)
        q_loss_elem = weights * td_error.pow(2)

        mask_4d = filled_float.unsqueeze(-1).unsqueeze(-1)
        total_agent_steps = mask_4d.sum() * self.n_agents + 1e-8
        per_channel_loss = (q_loss_elem * mask_4d).sum(dim=(0, 1, 2)) / total_agent_steps
        loss = per_channel_loss.mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip)
        self.optimizer.step()

        # 4. Target Network Update
        tau = self.target_update_interval_or_tau
        if tau >= 1.0:
            if step % int(tau) == 0:
                self.soft_update(1.0)
        else:
            self.soft_update(tau)

        coord_scores_list = coord_scores.detach().cpu().tolist()
        return {
            "loss": loss.item(),
            "value_loss": loss.item(),
            "epsilon": self.epsilon,
            **{
                f"coordination_score_{self.channel_names[m] if self.channel_names and m < len(self.channel_names) else f'ch{m}'}": coord_scores_list[m]
                for m in range(self.n_reward_channels)
            },
        }