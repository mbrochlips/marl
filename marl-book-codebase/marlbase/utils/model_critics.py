import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class FiLMBlockMultiLayers(nn.Module):
    """
    Pre-LN Channel-conditioned Feed-Forward Block with Identity FiLM Initialization.
    Supports both pre-broadcast (B, d_model) and per-channel (B, M, d_model) inputs.
    """
    def __init__(self, d_model, d_ffn):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.linear2 = nn.Linear(d_ffn, d_model)

        # Modulation generator: predicts (gamma, beta)
        self.film_proj = nn.Linear(d_model, d_ffn * 2)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.orthogonal_(self.linear1.weight, gain=1.0)
        nn.init.zeros_(self.linear1.bias)
        nn.init.orthogonal_(self.linear2.weight, gain=1.0)
        nn.init.zeros_(self.linear2.bias)

        # Zeroing weights and biases ensures gamma=0 and beta=0 at step 0
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(self, x, channel_emb):
        # x: (B, d_model) or (B, M, d_model), channel_emb: (M, d_model)
        norm_x = self.norm(x)
        h = self.linear1(norm_x)

        if h.ndim == 2:
            # Project shared state once, then broadcast across M channels before FiLM
            h = h.unsqueeze(1)
            x_res = x.unsqueeze(1)
        else:
            x_res = x

        film_params = self.film_proj(channel_emb)   # (M, 2 * d_ffn)
        gamma, beta = film_params.chunk(2, dim=-1)  # (M, d_ffn) each

        # At init: (1.0 + 0.0) * h + 0.0 = h (perfect identity)
        h = (1.0 + gamma.unsqueeze(0)) * h + beta.unsqueeze(0)
        h = F.gelu(h)

        out = self.linear2(h)
        return x_res + out


class FastChannelMLPCritic(nn.Module):
    """
    Lightweight shared-trunk MLP critic with per-channel linear readout heads.
    Matches standard MAPPO/OptiMAPPO sample speed while outputting channeled values.
    """
    def __init__(
        self,
        state_dim,
        n_agents,
        max_channels=32,
        d_model=128,
        n_heads=4,         # Unused; kept for config/signature compatibility
        d_ffn=256,         # Unused
        n_state_tokens=4,  # Unused; kept for config/signature compatibility
        n_film_blocks=2,   # Unused
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.d_model = d_model
        self.max_channels = max_channels

        self.trunk = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.Tanh(),
            nn.Linear(d_model, d_model),
            nn.Tanh(),
        )

        # Per-channel readout weights & biases indexed by active_indices
        self.head_weight = nn.Embedding(max_channels, n_agents * d_model)
        self.head_bias = nn.Embedding(max_channels, n_agents)

        self._reset_parameters()
        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def _reset_parameters(self):
        gain = math.sqrt(2.0)
        for m in self.trunk:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head_weight.weight, gain=1.0)
        nn.init.zeros_(self.head_bias.weight)

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.to(
            device=self.active_indices.device, dtype=torch.long
        )

    def forward(self, state):
        orig_shape = state.shape[:-1]
        state_flat = state.view(-1, state.shape[-1])

        z = self.trunk(state_flat)  # (B, d_model)

        M = self.active_indices.shape[0]
        w = self.head_weight(self.active_indices).view(M, self.n_agents, self.d_model)
        b = self.head_bias(self.active_indices)  # (M, n_agents)

        # (B, d_model) x (M, n_agents, d_model) -> (B, n_agents, M)
        values = torch.einsum("bd,mnd->bnm", z, w) + b.transpose(0, 1).unsqueeze(0)
        return values.view(*orig_shape, self.n_agents, M)
    

class FastChannelFiLMCritic(nn.Module):
    """
    Slim 1-block Channel-FiLM Critic with per-channel readout bias
    to eliminate the zero-init cold-start bottleneck.
    """
    def __init__(
        self,
        state_dim,
        n_agents,
        max_channels=32,
        d_model=64,
        d_ffn=128,
        n_film_blocks=1,
        n_heads=4,         # Unused; kept for config/signature compatibility
        n_state_tokens=4,  # Unused; kept for config/signature compatibility
        **kwargs,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.d_model = d_model
        self.max_channels = max_channels

        # Single projection (FiLM block handles the nonlinearity)
        self.state_encoder = nn.Linear(state_dim, d_model)
        nn.init.orthogonal_(self.state_encoder.weight, gain=1.0)
        nn.init.zeros_(self.state_encoder.bias)

        # Two-layer encoder
        # self.state_encoder = nn.Sequential( 
        #     nn.Linear(self.state_dim, d_model),
        #     nn.LayerNorm(d_model),
        #     nn.GELU(),
        #     nn.Linear(d_model, d_model),
        # )
        # nn.init.orthogonal_(self.state_encoder[0].weight, gain=1.0)
        # nn.init.zeros_(self.state_encoder[0].bias)
        # nn.init.orthogonal_(self.state_encoder[3].weight, gain=1.0)
        # nn.init.zeros_(self.state_encoder[3].bias)

        self.channel_embeddings = nn.Embedding(max_channels, d_model)
        nn.init.orthogonal_(self.channel_embeddings.weight)

        self.film_blocks = nn.ModuleList(
            [FiLMBlockMultiLayers(d_model, d_ffn) for _ in range(n_film_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.head = nn.Linear(d_model, n_agents)
        nn.init.orthogonal_(self.head.weight, gain=1.0)
        nn.init.zeros_(self.head.bias)

        # Per-channel baseline bias so channels separate on update 1
        self.channel_bias = nn.Embedding(max_channels, n_agents)
        nn.init.zeros_(self.channel_bias.weight)

        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.to(
            device=self.active_indices.device, dtype=torch.long
        )

    def forward(self, state):
        orig_shape = state.shape[:-1]
        state_flat = state.view(-1, state.shape[-1])

        x = self.state_encoder(state_flat)
        ch_embs = self.channel_embeddings(self.active_indices)

        for block in self.film_blocks:
            x = block(x, ch_embs)

        x_norm = self.final_norm(x)
        ch_bias = self.channel_bias(self.active_indices).unsqueeze(0)  # (1, M, n_agents)
        values = (self.head(x_norm) + ch_bias).transpose(1, 2)        # (B, n_agents, M)

        return values.view(*orig_shape, self.n_agents, ch_embs.shape[0])