from pathlib import Path
from typing import Sequence, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class CoordinationDetector(nn.Module):
    """Simple, vectorized, variance-aware multi-agent coordination detector."""

    def __init__(
        self,
        channel_names: Sequence[str],
        n_agents: int,
        confidence_lambda: float = 0.1,
        window_events: float = 300.0,
        z_score: float = 2.0,
    ):
        super().__init__()
        self.channel_names = list(channel_names)
        self.n_channels, self.n_agents = len(self.channel_names), n_agents
        self.confidence_lambda = confidence_lambda
        self.window_events = float(window_events)
        self.z_score = float(z_score)
        self.channel_to_idx = {name: i for i, name in enumerate(self.channel_names)}

        for prefix in ("solo", "joint"):
            self.register_buffer(f"{prefix}_n", torch.zeros(self.n_channels))
            self.register_buffer(f"{prefix}_mean", torch.zeros(self.n_channels))
            self.register_buffer(f"{prefix}_var", torch.zeros(self.n_channels))

        self.register_buffer("cumulative_joint_events", torch.zeros(self.n_channels))
        self.register_buffer("coordination_scores", torch.zeros(self.n_channels))

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"channel_names": self.channel_names, "state": self.state_dict()}, path)

    @torch.no_grad()
    def load(self, path: str):
        data = torch.load(path, map_location=self.coordination_scores.device)
        keys = [
            "coordination_scores",
            "cumulative_joint_events",
            "solo_n",
            "solo_mean",
            "solo_var",
            "joint_n",
            "joint_mean",
            "joint_var",
        ]
        for i, name in enumerate(data["channel_names"]):
            if name in self.channel_to_idx:
                idx = self.channel_to_idx[name]
                for k in keys:
                    getattr(self, k)[idx] = data["state"][k][i]

    @torch.no_grad()
    def _update_group(
        self,
        n_buf: torch.Tensor,
        mean_buf: torch.Tensor,
        var_buf: torch.Tensor,
        step_return: torch.Tensor,
        mask: torch.Tensor,
    ):
        k = mask.sum(dim=0).float()
        if not (k > 0).any():
            return

        b_mean = (step_return * mask).sum(dim=0) / k.clamp(min=1.0)
        b_var = ((step_return - b_mean).square() * mask).sum(dim=0) / k.clamp(min=1.0)

        n_new = (n_buf + k).clamp(max=self.window_events)
        alpha = (k / n_new.clamp(min=1.0)).clamp(max=1.0)
        delta = b_mean - mean_buf

        mean_buf.add_(alpha * delta)
        var_buf.copy_((1.0 - alpha) * var_buf + alpha * b_var + alpha * (1.0 - alpha) * delta.square())
        n_buf.copy_(n_new)

    @torch.no_grad()
    def update(self, rewards: torch.Tensor, filled_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # [T * B, n_agents, n_channels]
        rews = rewards.reshape(-1, self.n_agents, self.n_channels).float()
        if filled_mask is not None:
            rews = torch.where(filled_mask.bool().reshape(-1, 1, 1), rews, 0.0)

        # Collapse agents to 2D [M, C], supporting both positive and negative rewards
        is_active = rews.abs() > 1e-4
        active = is_active.sum(dim=1)
        step_return = (rews * is_active).sum(dim=1) / active.clamp(min=1)

        solo_mask, joint_mask = (active == 1), (active >= 2)
        self._update_group(self.solo_n, self.solo_mean, self.solo_var, step_return, solo_mask)
        self._update_group(self.joint_n, self.joint_mean, self.joint_var, step_return, joint_mask)
        self.cumulative_joint_events.add_(joint_mask.sum(dim=0))

        # Standard error with peer-variance fallback for n < 5 and Bessel correction (n - 1)
        j_var = torch.where(self.joint_n >= 5, self.joint_var, torch.maximum(self.joint_var, self.solo_var))
        s_var = torch.where(self.solo_n >= 5, self.solo_var, torch.maximum(self.solo_var, self.joint_var))
        se = torch.sqrt(
            torch.where(self.joint_n > 0, j_var / (self.joint_n - 1).clamp(min=1.0), 0.0)
            + torch.where(self.solo_n > 0, s_var / (self.solo_n - 1).clamp(min=1.0), 0.0)
            + 1e-12
        )

        surplus = F.relu(self.joint_mean - self.solo_mean - self.z_score * se)
        denom = self.joint_mean + (-self.solo_mean).clamp(min=0.0) + 1e-6
        normalized_surplus = torch.where(self.joint_mean > 0.0, surplus / denom, 0.0).clamp(0.0, 1.0)

        confidence = 1.0 - torch.exp(-self.confidence_lambda * self.cumulative_joint_events)
        self.coordination_scores.copy_(normalized_surplus * confidence)
        return self.get_scores()

    def get_scores_dict(self) -> Dict[str, float]:
        return dict(zip(self.channel_names, self.get_scores().tolist()))

    def get_scores(self) -> torch.Tensor:
        return self.coordination_scores

class DummyDetector(CoordinationDetector):
    def __init__(self, channel_names: Sequence[str], n_agents: int, confidence_lambda: float = 0.35):
        super().__init__(channel_names, n_agents, confidence_lambda)

        self.channel_names = list(channel_names)
        self.n_channels = len(self.channel_names)
        self.coordination_scores = torch.zeros(self.n_channels)

    def update(self, rewards: torch.Tensor, filled_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.coordination_scores
    
    def get_scores(self) -> torch.Tensor:
        return self.coordination_scores
    
    def get_scores_dict(self) -> Dict[str, float]:
        return dict(zip(self.channel_names, self.coordination_scores.tolist()))
    
    def load(self, path: str):
        return None
    
    def save(self, path: str):
        return None