from einops import rearrange
import copy
from gymnasium.spaces import flatdim
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch import optim

from marlbase.utils.models import MultiAgentIndependentNetwork, MultiAgentSharedNetwork
from marlbase.utils.utils import MultiCategorical
from marlbase.utils.standardise_stream import RunningMeanStd
from marlbase.utils.detectors import CoordinationDetector, DummyDetector
from marlbase.utils.model_critics import FastChannelFiLMQCritic


def _split_batch(splits):
    def thunk(batch):
        return torch.split(batch, splits, dim=-1)
    return thunk


def compute_multichannel_gae(
    rewards,       # (T, B, N, M)
    dones,         # (T, B, N)
    values,        # (T, B, N, M)
    next_values,   # (T, B, N, M)
    gamma,
    gae_lambda,
):
    """Vectorized Multi-Channel Generalized Advantage Estimation."""
    T, B, N, M = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, N, M, device=rewards.device)

    non_terminals = 1.0 - dones.unsqueeze(-1).float()

    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * non_terminals[t] - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminals[t] * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


class MAPPOOTQNetwork(nn.Module):
    """
    MAPPO-OT-FC with Per-Channel Action Values Q_i^{(m)}(s_t, a_i).
    Decomposes raw advantages into:
      A = (Q_taken - V) + (R - Q_taken)
    and applies channel optimism alpha^{(m)} only to negative partner/env surprises (R - Q_taken < 0),
    keeping the agent's own action choice (Q_taken - V) unscaled.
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
        self.gae_lambda = getattr(cfg, "gae_lambda", 0.95)
        self.clip_param = getattr(cfg, "clip_param", 0.2)
        self.ppo_epochs = getattr(cfg, "ppo_epochs", 10)
        self.num_mini_batches = getattr(cfg, "num_mini_batches", 1)
        self.value_loss_coef = cfg.value_loss_coef
        self.entropy_coef = cfg.entropy_coef
        self.grad_clip = cfg.grad_clip
        self.use_clipped_value_loss = getattr(cfg, "use_clipped_value_loss", True)
        self.optimism_alpha = getattr(cfg, "optimism_alpha", 0.1)

        self.n_agents = len(obs_space)
        obs_dims = [flatdim(o) for o in obs_space]
        self.act_dims = [flatdim(a) for a in action_space]
        self.max_act_dim = max(self.act_dims)

        self.max_channels = getattr(cfg, "max_channels", 32)

        # Late binding in set_active_channels
        self.n_reward_channels = None
        self.channel_names = None
        self.active_channel_indices = None
        self.coord_detector = None
        self.ret_ms = None
        self.standardise_returns = cfg.standardise_returns

        self.register_buffer("basis_coord_scores", torch.zeros(self.max_channels))

        # Actor
        self.use_rnn = actor.use_rnn
        if not actor.parameter_sharing:
            self.actor = MultiAgentIndependentNetwork(
                obs_dims, list(actor.layers), self.act_dims, actor.use_rnn, actor.use_orthogonal_init
            )
        else:
            self.actor = MultiAgentSharedNetwork(
                obs_dims, list(actor.layers), self.act_dims, actor.parameter_sharing, actor.use_rnn, actor.use_orthogonal_init
            )

        # Detector & FiLM Q-Critic
        self.centralised_critic = critic.centralised
        self.detector_cls = (
            CoordinationDetector
            if critic.optimistic_targets
            else DummyDetector
        )

        self.critic = FastChannelFiLMQCritic(
            state_dim=sum(obs_dims) if self.centralised_critic else obs_dims[0],
            n_agents=self.n_agents,
            act_dims=self.act_dims,
            max_channels=self.max_channels,
            d_model=getattr(cfg, "critic_d_model", 128),
            d_ffn=getattr(cfg, "critic_d_ffn", 256),
            n_film_blocks=getattr(cfg, "n_film_blocks", 1),
        )

        self.to(device)

        self.trainable_params = list(self.actor.parameters()) + list(self.critic.parameters())
        optimizer_cls = getattr(optim, cfg.optimizer) if isinstance(cfg.optimizer, str) else cfg.optimizer
        self.optimizer = optimizer_cls(self.trainable_params, lr=cfg.lr)

        self.split_obs = _split_batch([flatdim(s) for s in obs_space])
        self.split_act = _split_batch(self.n_agents * [1])

    def set_active_channels(self, active_indices: torch.Tensor, channel_names=None, **kwargs):
        self.active_channel_indices = active_indices.to(self.device)
        self.n_reward_channels = len(active_indices)

        if channel_names is not None:
            self.channel_names = list(channel_names)
        else:
            self.channel_names = [f"channel_{i}" for i in range(self.n_reward_channels)]

        self.critic.set_active_channels(self.active_channel_indices)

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
        return self.actor.init_hiddens(batch_size, self.device)

    def get_dist(self, action_logits, action_mask=None):
        if action_mask is not None:
            masked_logits = []
            for logits, mask in zip(action_logits, action_mask):
                m = mask[..., : logits.shape[-1]]
                masked_logits.append(logits * m + (1.0 - m) * -1e8)
            action_logits = masked_logits
        return MultiCategorical([Categorical(logits=logits) for logits in action_logits])

    def _get_probs_tensor(self, obs_inputs, actor_hiddens=None, action_mask=None):
        """Returns policy action probabilities of shape (*batch, n_agents, max_act_dim)."""
        actor_logits, actor_hiddens = self.actor(obs_inputs, actor_hiddens)
        probs_agents = []
        for i, logits in enumerate(actor_logits):
            if action_mask is not None:
                m = action_mask[i][..., : logits.shape[-1]]
                logits = logits * m + (1.0 - m) * -1e8
            probs_i = F.softmax(logits, dim=-1)
            if probs_i.shape[-1] < self.max_act_dim:
                probs_i = F.pad(probs_i, (0, self.max_act_dim - probs_i.shape[-1]), value=0.0)
            probs_agents.append(probs_i)
        # Stack along n_agents dimension (dim=-2)
        return torch.stack(probs_agents, dim=-2), actor_logits, actor_hiddens

    def _gather_q(self, q_all, actions):
        """Gathers Q(s, a_i) from (*batch, N, M, A) using actions of shape (*batch, N) or (*batch, N, 1)."""
        if isinstance(actions, (list, tuple)):
            actions_idx = torch.cat(actions, dim=-1).long()
        else:
            actions_idx = actions.long()
        if actions_idx.ndim == q_all.ndim - 1 and actions_idx.shape[-1] == 1:
            actions_idx = actions_idx.squeeze(-1)
        idx = actions_idx.unsqueeze(-1).unsqueeze(-1).expand(*q_all.shape[:-1], 1)
        return q_all.gather(dim=-1, index=idx).squeeze(-1)

    def act(self, inputs, actor_hiddens, action_mask=None):
        inputs = [i.unsqueeze(0) for i in inputs]
        actor_logits, actor_hiddens = self.actor(inputs, actor_hiddens)
        actor_logits = [logits.squeeze(0) for logits in actor_logits]
        dist = self.get_dist(actor_logits, action_mask)
        actions = dist.sample()
        log_probs = torch.cat(dist.log_probs(actions), dim=-1)
        return torch.stack(actions, dim=0), actor_hiddens, log_probs

    def get_q_values(self, inputs):
        state = torch.cat(inputs, dim=-1) if self.centralised_critic else inputs[0]
        return self.critic(state)

    def get_value(self, inputs, probs=None, action_mask=None, **kwargs):
        q_all = self.get_q_values(inputs)
        if probs is None:
            probs, _, _ = self._get_probs_tensor(inputs, None, action_mask)
        return (q_all * probs.unsqueeze(-2)).sum(dim=-1)

    def evaluate_actions(self, inputs, action, actor_hiddens=None, action_mask=None, state=None):
        if state is None:
            state = inputs
        q_all = self.get_q_values(state)
        q_taken = self._gather_q(q_all, action)

        actor_features, actor_hiddens = self.actor(inputs, actor_hiddens)
        dist = self.get_dist(actor_features, action_mask)
        action_log_probs = torch.cat(dist.log_probs(action), dim=-1)
        dist_entropy = torch.stack(dist.entropy(), dim=-1).sum(dim=-1)
        return q_taken, action_log_probs, dist_entropy, actor_hiddens

    def soft_update(self, tau):
        # Kept as a no-op for transfer loader compatibility
        return

    def update(self, batch, step):
        T, B = batch.rewards.shape[:2]

        filled_float = batch.filled.float()
        batch_dones = batch.dones.float().unsqueeze(-1).repeat(1, 1, self.n_agents)
        dones_slice = batch_dones[1:] if batch_dones.shape[0] == T + 1 else batch_dones

        # 1. Target Values, Q(s, a), and GAE
        with torch.no_grad():
            all_obs_split = self.split_obs(batch.obss)
            all_action_masks = (
                rearrange(batch.action_masks, "E B N A -> N E B A")
                if batch.action_masks is not None
                else None
            )

            all_q_vals = self.get_q_values(all_obs_split)  # (T+1, B, N, M, A)
            all_probs, all_actor_logits, _ = self._get_probs_tensor(
                all_obs_split, None, all_action_masks
            )
            all_values = (all_q_vals * all_probs.unsqueeze(-2)).sum(dim=-1)  # (T+1, B, N, M)

            v_preds = all_values[:-1]
            next_v_preds = all_values[1:]
            q_preds = self._gather_q(all_q_vals[:-1], batch.actions)  # (T, B, N, M)

            if self.standardise_returns:
                std = torch.sqrt(self.ret_ms.var + 1e-8)
                v_preds_raw = v_preds * std + self.ret_ms.mean
                next_v_preds_raw = next_v_preds * std + self.ret_ms.mean
                q_preds_raw = q_preds * std + self.ret_ms.mean
            else:
                v_preds_raw, next_v_preds_raw, q_preds_raw = v_preds, next_v_preds, q_preds

            raw_advantages, raw_returns = compute_multichannel_gae(
                batch.rewards,
                dones_slice,
                v_preds_raw,
                next_v_preds_raw,
                self.gamma,
                self.gae_lambda,
            )

            if self.standardise_returns:
                self.ret_ms.update(raw_returns)
                target_returns = (raw_returns - self.ret_ms.mean) / torch.sqrt(self.ret_ms.var + 1e-8)
            else:
                target_returns = raw_returns

            if hasattr(batch, "action_log_probs") and batch.action_log_probs is not None:
                old_action_log_probs = (
                    batch.action_log_probs[:-1]
                    if batch.action_log_probs.shape[0] == batch.obss.shape[0]
                    else batch.action_log_probs
                )
            else:
                step_masks = [m[:-1] for m in all_action_masks] if all_action_masks is not None else None
                step_logits = [l[:-1] for l in all_actor_logits]
                dist = self.get_dist(step_logits, step_masks)
                old_action_log_probs = torch.cat(dist.log_probs(self.split_act(batch.actions)), dim=-1)

        # 2. Action-Attributed Coordination Optimism:
        #    A = (Q_taken - V) + (R - Q_taken), with optimism applied only to (R - Q_taken) < 0
        coord_scores = self.coord_detector.update(batch.rewards, filled_float)
        self.basis_coord_scores[self.active_channel_indices] = coord_scores.detach()

        alpha = 1.0 - coord_scores * (1.0 - self.optimism_alpha)
        alpha_broadcast = alpha.view(1, 1, 1, -1)

        choice_adv = q_preds_raw - v_preds_raw
        surprise_adv = raw_advantages - choice_adv  # equals raw_returns - q_preds_raw

        transformed_surprise = torch.where(
            surprise_adv < 0.0,
            alpha_broadcast * surprise_adv,
            surprise_adv,
        )
        transformed_advantages = choice_adv + transformed_surprise
        total_advantage = transformed_advantages.sum(dim=-1)

        active_mask = filled_float.unsqueeze(-1).expand_as(total_advantage)
        adv_denom = active_mask.sum() + 1e-8
        adv_mean = (total_advantage * active_mask).sum() / adv_denom
        adv_std = torch.sqrt(
            (((total_advantage - adv_mean) ** 2) * active_mask).sum() / adv_denom + 1e-8
        )
        norm_total_advantage = (total_advantage - adv_mean) / (adv_std + 1e-8)

        # 3. PPO Mini-Batch Update
        mini_batch_size = max(1, B // self.num_mini_batches)
        epoch_actor_losses, epoch_value_losses = [], []
        epoch_entropies, epoch_approx_kls, epoch_clip_fracs = [], [], []

        for _ in range(self.ppo_epochs):
            env_perm = torch.randperm(B)
            for start_idx in range(0, B, mini_batch_size):
                end_idx = min(start_idx + mini_batch_size, B)
                batch_indices = env_perm[start_idx:end_idx]

                mb_obss = batch.obss[:-1, batch_indices]
                mb_actions = batch.actions[:, batch_indices]
                mb_filled = filled_float[:, batch_indices]
                mb_old_log_probs = old_action_log_probs[:, batch_indices]
                mb_adv = norm_total_advantage[:, batch_indices]
                mb_target_ret = target_returns[:, batch_indices]
                mb_q_preds_old = q_preds[:, batch_indices]

                mb_action_masks = (
                    rearrange(batch.action_masks[:-1, batch_indices], "E B N A -> N E B A")
                    if batch.action_masks is not None
                    else None
                )

                new_q_values, new_log_probs, entropy, _ = self.evaluate_actions(
                    self.split_obs(mb_obss),
                    self.split_act(mb_actions),
                    action_mask=mb_action_masks,
                )

                # Actor Loss
                ratio = torch.exp(new_log_probs - mb_old_log_probs.detach())
                surr1 = ratio * mb_adv.detach()
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * mb_adv.detach()
                actor_loss = -torch.min(surr1, surr2).sum(dim=-1) - self.entropy_coef * entropy
                actor_loss = (actor_loss * mb_filled).sum() / (mb_filled.sum() + 1e-8)

                # Critic Loss (on Q(s_t, a_{i,t}) toward target_returns)
                q_target = mb_target_ret.detach()
                if self.use_clipped_value_loss:
                    q_old = mb_q_preds_old.detach()
                    q_pred_clipped = q_old + torch.clamp(
                        new_q_values - q_old, -self.clip_param, self.clip_param
                    )
                    qf_loss1 = (new_q_values - q_target).pow(2)
                    qf_loss2 = (q_pred_clipped - q_target).pow(2)
                    channel_qf_loss = torch.max(qf_loss1, qf_loss2)
                else:
                    channel_qf_loss = (new_q_values - q_target).pow(2)

                mb_mask = mb_filled.unsqueeze(-1).unsqueeze(-1)
                total_agent_steps = mb_mask.sum() * self.n_agents + 1e-8
                per_channel_loss = (channel_qf_loss * mb_mask).sum(dim=(0, 1, 2)) / total_agent_steps
                total_value_loss = per_channel_loss.mean()

                # Optimization step
                loss = actor_loss + self.value_loss_coef * total_value_loss
                self.optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.trainable_params, self.grad_clip)
                self.optimizer.step()

                with torch.no_grad():
                    ratio_diff = ratio - 1.0
                    approx_kl = (ratio_diff - torch.log(ratio)).mean()
                    clip_frac = (ratio_diff.abs() > self.clip_param).float().mean()
                    mb_entropy = (entropy * mb_filled).sum() / (mb_filled.sum() + 1e-8)

                    epoch_actor_losses.append(actor_loss.detach())
                    epoch_value_losses.append(total_value_loss.detach())
                    epoch_entropies.append(mb_entropy.detach())
                    epoch_approx_kls.append(approx_kl.detach())
                    epoch_clip_fracs.append(clip_frac.detach())

        mean_actor_loss = torch.stack(epoch_actor_losses).mean().item()
        mean_value_loss = torch.stack(epoch_value_losses).mean().item()
        coord_scores_list = coord_scores.detach().cpu().tolist()

        return {
            "loss": mean_actor_loss + self.value_loss_coef * mean_value_loss,
            "actor_loss": mean_actor_loss,
            "value_loss": mean_value_loss,
            "entropy": torch.stack(epoch_entropies).mean().item(),
            "approx_kl": torch.stack(epoch_approx_kls).mean().item(),
            "clip_frac": torch.stack(epoch_clip_fracs).mean().item(),
            **{
                f"coordination_score_{self.channel_names[m] if self.channel_names and m < len(self.channel_names) else f'ch{m}'}": coord_scores_list[m]
                for m in range(self.n_reward_channels)
            },
        }


class HystereticOTQNetwork(nn.Module):
    """
    Off-Policy Hysteretic Actor-Critic with Decomposed Reward Channels.
    - Critic: FastChannelFiLMQCritic + Target Critic, trained with hysteretic TD loss
      weighted by CoordinationDetector pessimism factors alpha^{(m)}.
    - Actor: Decentralized stochastic policy maximizing raw-scale summed Q_i^{(m)}(s_t, a_i)
      with entropy regularization (Discrete SAC / Expected-SARSA style).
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
        self.entropy_coef = cfg.entropy_coef
        self.grad_clip = cfg.grad_clip
        self.optimism_alpha = getattr(cfg, "optimism_alpha", 0.1)
        self.target_update_interval_or_tau = getattr(cfg, "target_update_interval_or_tau", 0.005)
        self.critic_updates_per_step = getattr(cfg, "critic_updates_per_step", 1)
        self.standardise_actor_q = getattr(cfg, "standardise_actor_q", False)

        self.n_agents = len(obs_space)
        obs_dims = [flatdim(o) for o in obs_space]
        self.act_dims = [flatdim(a) for a in action_space]
        self.max_act_dim = max(self.act_dims)

        self.max_channels = getattr(cfg, "max_channels", 32)

        # Late binding in set_active_channels
        self.n_reward_channels = None
        self.channel_names = None
        self.active_channel_indices = None
        self.coord_detector = None
        self.ret_ms = None
        self.standardise_returns = cfg.standardise_returns

        self.register_buffer("basis_coord_scores", torch.zeros(self.max_channels))

        # 1. Decentralized Actor
        self.use_rnn = actor.use_rnn
        if not actor.parameter_sharing:
            self.actor = MultiAgentIndependentNetwork(
                obs_dims, list(actor.layers), self.act_dims, actor.use_rnn, actor.use_orthogonal_init
            )
        else:
            self.actor = MultiAgentSharedNetwork(
                obs_dims, list(actor.layers), self.act_dims, actor.parameter_sharing, actor.use_rnn, actor.use_orthogonal_init
            )

        # 2. Coordination Detector & Channel-FiLM Q-Critic
        self.centralised_critic = critic.centralised
        self.detector_cls = (
            CoordinationDetector
            if critic.optimistic_targets
            else DummyDetector
        )

        self.critic = FastChannelFiLMQCritic(
            state_dim=sum(obs_dims) if self.centralised_critic else obs_dims[0],
            n_agents=self.n_agents,
            act_dims=self.act_dims,
            max_channels=self.max_channels,
            d_model=getattr(cfg, "critic_d_model", 128),
            d_ffn=getattr(cfg, "critic_d_ffn", 256),
            n_film_blocks=getattr(cfg, "n_film_blocks", 1),
        )

        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad = False

        self.soft_update(1.0)
        self.to(device)

        # Separate optimizers for critic and actor
        optimizer_cls = getattr(optim, cfg.optimizer) if isinstance(cfg.optimizer, str) else cfg.optimizer
        actor_lr = getattr(cfg, "actor_lr", cfg.lr)
        critic_lr = getattr(cfg, "critic_lr", cfg.lr)
        self.actor_optimizer = optimizer_cls(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optimizer_cls(self.critic.parameters(), lr=critic_lr)

        self.split_obs = _split_batch([flatdim(s) for s in obs_space])
        self.split_act = _split_batch(self.n_agents * [1])

    def set_active_channels(self, active_indices: torch.Tensor, channel_names=None, **kwargs):
        self.active_channel_indices = active_indices.to(self.device)
        self.n_reward_channels = len(active_indices)

        if channel_names is not None:
            self.channel_names = list(channel_names)
        else:
            self.channel_names = [f"channel_{i}" for i in range(self.n_reward_channels)]

        self.critic.set_active_channels(self.active_channel_indices)
        self.target_critic.set_active_channels(self.active_channel_indices)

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
        return self.actor.init_hiddens(batch_size, self.device)

    def get_dist(self, action_logits, action_mask=None):
        if action_mask is not None:
            masked_logits = []
            for logits, mask in zip(action_logits, action_mask):
                m = mask[..., : logits.shape[-1]]
                masked_logits.append(logits * m + (1.0 - m) * -1e8)
            action_logits = masked_logits
        return MultiCategorical([Categorical(logits=logits) for logits in action_logits])

    def _get_probs_and_entropy(self, obs_inputs, action_mask=None):
        """Returns differentiable policy probs (*batch, N, A_max) and entropy (*batch, N)."""
        actor_logits, actor_hiddens = self.actor(obs_inputs, None)
        probs_agents = []
        masked_logits_list = []

        for i, logits in enumerate(actor_logits):
            if action_mask is not None:
                m = action_mask[i][..., : logits.shape[-1]]
                logits = logits * m + (1.0 - m) * -1e8
            masked_logits_list.append(logits)

            probs_i = F.softmax(logits, dim=-1)
            if action_mask is not None:
                m = action_mask[i][..., : logits.shape[-1]]
                probs_i = probs_i * m
                probs_i = probs_i / probs_i.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            if probs_i.shape[-1] < self.max_act_dim:
                probs_i = F.pad(probs_i, (0, self.max_act_dim - probs_i.shape[-1]), value=0.0)
            probs_agents.append(probs_i)

        dist = MultiCategorical([Categorical(logits=l) for l in masked_logits_list])
        dist_entropy = torch.stack(dist.entropy(), dim=-1)
        return torch.stack(probs_agents, dim=-2), dist_entropy, actor_hiddens

    def _gather_q(self, q_all, actions):
        if isinstance(actions, (list, tuple)):
            actions_idx = torch.cat(actions, dim=-1).long()
        else:
            actions_idx = actions.long()
        if actions_idx.ndim == q_all.ndim - 1 and actions_idx.shape[-1] == 1:
            actions_idx = actions_idx.squeeze(-1)
        idx = actions_idx.unsqueeze(-1).unsqueeze(-1).expand(*q_all.shape[:-1], 1)
        return q_all.gather(dim=-1, index=idx).squeeze(-1)

    def act(self, inputs, actor_hiddens, action_mask=None):
        inputs = [i.unsqueeze(0) for i in inputs]
        actor_logits, actor_hiddens = self.actor(inputs, actor_hiddens)
        actor_logits = [logits.squeeze(0) for logits in actor_logits]
        dist = self.get_dist(actor_logits, action_mask)
        actions = dist.sample()
        log_probs = torch.cat(dist.log_probs(actions), dim=-1)
        return torch.stack(actions, dim=0), actor_hiddens, log_probs

    def get_q_values(self, inputs, target=False):
        state = torch.cat(inputs, dim=-1) if self.centralised_critic else inputs[0]
        critic_net = self.target_critic if target else self.critic
        return critic_net(state)

    def get_value(self, inputs, probs=None, action_mask=None, target=False):
        q_all = self.get_q_values(inputs, target=target)
        if probs is None:
            probs, _, _ = self._get_probs_and_entropy(inputs, action_mask)
        return (q_all * probs.unsqueeze(-2)).sum(dim=-1)

    def soft_update(self, tau):
        with torch.no_grad():
            for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
                target_param.data.copy_((1.0 - tau) * target_param.data + tau * param.data)

    def _extract_transitions(self, batch):
        T, B = batch.rewards.shape[:2]
        if hasattr(batch, "next_obss") and batch.next_obss is not None and batch.obss.shape[0] == T:
            obs_t, obs_tp1 = batch.obss, batch.next_obss
        else:
            obs_t, obs_tp1 = batch.obss[:-1], batch.obss[1:]

        if batch.action_masks is None:
            mask_t, mask_tp1 = None, None
        elif hasattr(batch, "next_action_masks") and batch.next_action_masks is not None:
            mask_t = rearrange(batch.action_masks, "E B N A -> N E B A")
            mask_tp1 = rearrange(batch.next_action_masks, "E B N A -> N E B A")
        elif batch.action_masks.shape[0] == T + 1:
            mask_t = rearrange(batch.action_masks[:-1], "E B N A -> N E B A")
            mask_tp1 = rearrange(batch.action_masks[1:], "E B N A -> N E B A")
        else:
            mask_t = rearrange(batch.action_masks, "E B N A -> N E B A")
            mask_tp1 = mask_t

        return obs_t, obs_tp1, mask_t, mask_tp1

    @torch.no_grad()
    def record_detector(self, rewards, filled=None):
        """Optional helper if the runner feeds fresh environment transitions directly."""
        filled_float = filled.float() if filled is not None else None
        coord_scores = self.coord_detector.update(rewards, filled_float)
        self.basis_coord_scores[self.active_channel_indices] = coord_scores.detach()
        return coord_scores

    def update(self, batch, step, update_detector=True):
        T, B = batch.rewards.shape[:2]
        filled_float = batch.filled.float()
        filled_bool = filled_float.bool()

        batch_dones = batch.dones.float().unsqueeze(-1).repeat(1, 1, self.n_agents)
        dones_slice = batch_dones[1:] if batch_dones.shape[0] == T + 1 else batch_dones
        non_terminals = (1.0 - dones_slice).unsqueeze(-1)  # (T, B, N, 1)

        obs_t, obs_tp1, mask_t, mask_tp1 = self._extract_transitions(batch)
        obs_t_split = self.split_obs(obs_t)
        obs_tp1_split = self.split_obs(obs_tp1)

        # 1. Update Coordination Detector & compute channel pessimism alpha^{(m)}
        if update_detector:
            coord_scores = self.record_detector(batch.rewards, filled_float)
        else:
            coord_scores = self.coord_detector.get_scores()

        alpha = 1.0 - coord_scores * (1.0 - self.optimism_alpha)
        alpha_broadcast = alpha.view(1, 1, 1, -1)  # (1, 1, 1, M)

        # 2. Compute Off-Policy Hysteretic TD Target (under current policy at t+1)
        with torch.no_grad():
            next_probs, _, _ = self._get_probs_and_entropy(obs_tp1_split, mask_tp1)  # (T, B, N, A)
            next_q_target = self.get_q_values(obs_tp1_split, target=True)            # (T, B, N, M, A)
            next_v_target = (next_q_target * next_probs.unsqueeze(-2)).sum(dim=-1)   # (T, B, N, M)

            if self.standardise_returns:
                std = torch.sqrt(self.ret_ms.var + 1e-8)
                next_v_target_raw = next_v_target * std + self.ret_ms.mean
            else:
                next_v_target_raw = next_v_target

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

        # 3. Hysteretic Q-Critic Update(s)
        mask_4d = filled_float.unsqueeze(-1).unsqueeze(-1)
        total_agent_steps = mask_4d.sum() * self.n_agents + 1e-8

        q_losses = []
        for _ in range(self.critic_updates_per_step):
            q_all = self.get_q_values(obs_t_split, target=False)     # (T, B, N, M, A)
            q_taken = self._gather_q(q_all, batch.actions)           # (T, B, N, M)

            td_error = td_target.detach() - q_taken
            hysteretic_weights = torch.where(td_error >= 0.0, 1.0, alpha_broadcast)
            q_loss_elem = hysteretic_weights * td_error.pow(2)

            per_channel_loss = (q_loss_elem * mask_4d).sum(dim=(0, 1, 2)) / total_agent_steps
            q_loss = per_channel_loss.mean()

            self.critic_optimizer.zero_grad()
            q_loss.backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
            self.critic_optimizer.step()
            q_losses.append(q_loss.detach())

        # 4. Off-Policy Discrete Actor Update (maximizes raw-scale summed Q + entropy)
        probs, dist_entropy, _ = self._get_probs_and_entropy(obs_t_split, mask_t)
        with torch.no_grad():
            q_eval = self.get_q_values(obs_t_split, target=False)  # (T, B, N, M, A)
            if self.standardise_returns:
                std = torch.sqrt(self.ret_ms.var + 1e-8).view(1, 1, self.n_agents, self.n_reward_channels, 1)
                mean = self.ret_ms.mean.view(1, 1, self.n_agents, self.n_reward_channels, 1)
                q_raw = q_eval * std + mean
            else:
                q_raw = q_eval

            q_total_raw = q_raw.sum(dim=-2)  # (T, B, N, A)

            # Subtract state baseline V(s) (zero gradient bias, lowers variance)
            v_total_raw = (probs.detach() * q_total_raw).sum(dim=-1, keepdim=True)
            q_adv = q_total_raw - v_total_raw

            if self.standardise_actor_q:
                active_q_mask = filled_float.unsqueeze(-1).unsqueeze(-1).expand_as(q_adv)
                q_std = torch.sqrt((q_adv.pow(2) * active_q_mask).sum() / (active_q_mask.sum() + 1e-8) + 1e-8)
                q_adv = q_adv / q_std

        expected_q = (probs * q_adv.detach()).sum(dim=-1)  # (T, B, N)
        actor_loss_elem = -expected_q - self.entropy_coef * dist_entropy
        actor_loss = (actor_loss_elem.sum(dim=-1) * filled_float).sum() / (filled_float.sum() + 1e-8)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_optimizer.step()

        # 5. Target Critic Update
        tau = self.target_update_interval_or_tau
        if tau >= 1.0:
            if step % int(tau) == 0:
                self.soft_update(1.0)
        else:
            self.soft_update(tau)

        mean_q_loss = torch.stack(q_losses).mean().item()
        actor_loss_val = actor_loss.item()
        entropy_val = ((dist_entropy.sum(dim=-1) * filled_float).sum() / (filled_float.sum() + 1e-8)).item()
        coord_scores_list = coord_scores.detach().cpu().tolist()

        return {
            "loss": actor_loss_val + mean_q_loss,
            "actor_loss": actor_loss_val,
            "value_loss": mean_q_loss,
            "entropy": entropy_val,
            **{
                f"coordination_score_{self.channel_names[m] if self.channel_names and m < len(self.channel_names) else f'ch{m}'}": coord_scores_list[m]
                for m in range(self.n_reward_channels)
            },
        }