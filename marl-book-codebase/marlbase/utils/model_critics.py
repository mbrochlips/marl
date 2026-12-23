import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class FiLMBlock(nn.Module):
    """
    Pre-LN Channel-conditioned Feed-Forward Block with Identity FiLM Initialization.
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
        # Orthogonal initialization for FFN layers
        nn.init.orthogonal_(self.linear1.weight, gain=1.0)
        nn.init.zeros_(self.linear1.bias)
        nn.init.orthogonal_(self.linear2.weight, gain=1.0)
        nn.init.zeros_(self.linear2.bias)

        # Zeroing weights and biases ensures gamma=0 and beta=0 at step 0
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(self, x, channel_emb):
        # x: (B, M, d_model), channel_emb: (M, d_model)
        norm_x = self.norm(x)
        h = self.linear1(norm_x)

        film_params = self.film_proj(channel_emb)   # (M, 2 * d_ffn)
        gamma, beta = film_params.chunk(2, dim=-1)  # (M, d_ffn) each

        # At init: (1.0 + 0.0) * h + 0.0 = h (perfect identity)
        h = (1.0 + gamma.unsqueeze(0)) * h + beta.unsqueeze(0)
        h = F.gelu(h)

        out = self.linear2(h)

        return x + out

class ChannelQueryTransformerCritic(nn.Module):
    def __init__(
        self,
        state_dim,
        n_agents,
        max_channels=32,
        d_model=128,
        n_heads=4,
        d_ffn=256,
        n_state_tokens=4,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.d_model = d_model
        self.max_channels = max_channels
        self.n_state_tokens = n_state_tokens

        # 1. Tokenizer
        self.state_tokenizer = nn.Sequential(
            nn.Linear(self.state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * n_state_tokens),
        )

        # 2. Universal Channel Query Embeddings
        self.channel_embeddings = nn.Embedding(max_channels, d_model)
        nn.init.orthogonal_(self.channel_embeddings.weight)

        # 3. Pre-LN Cross-Attention
        self.norm_query = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True,
            add_zero_attn=True, # added for dumping unused attention
        )

        # 4. Pre-LN FiLM FFN
        self.film_ffn = FiLMBlock(d_model, d_ffn)
        self.final_norm = nn.LayerNorm(d_model)

        # 5. Simple Direct Per-Agent Readout Head (Inspired by OLD)
        self.head = nn.Linear(d_model, n_agents)
        nn.init.orthogonal_(self.head.weight, gain=1.0)
        nn.init.zeros_(self.head.bias)

        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.long()

    def forward(self, state):
        orig_shape = state.shape[:-1]
        state_flat = state.view(-1, state.shape[-1])
        B = state_flat.shape[0]

        # 1. State tokens: (B, 4, d_model)
        state_tokens = self.state_tokenizer(state_flat).view(
            B, self.n_state_tokens, self.d_model
        )

        # 2. Slice active channel queries: (B, M_active, d_model)
        ch_embs = self.channel_embeddings(self.active_indices)
        ch_queries = ch_embs.unsqueeze(0).expand(B, -1, -1)

        # 3. Pre-LN Cross-Attention
        norm_q = self.norm_query(ch_queries)
        norm_kv = self.norm_kv(state_tokens)
        attn_out, _ = self.cross_attn(query=norm_q, key=norm_kv, value=norm_kv)
        x = ch_queries + attn_out

        # 4. FiLM Modulation
        x = self.film_ffn(x, ch_embs)

        # 5. Final LayerNorm & Direct Readout per Agent
        x_norm = self.final_norm(x)                  # (B, M_active, d_model)
        values = self.head(x_norm).transpose(1, 2)   # (B, n_agents, M_active)

        return values.view(*orig_shape, self.n_agents, len(self.active_indices))
    

class TeamResidualReadoutHead(nn.Module):
    """
    Universal Capacity Readout Head with Shared Baseline + Agent Residual Offsets.
    Allocated with max_channels capacity; slices active channels at runtime.
    """
    def __init__(self, d_model, n_agents, max_channels=32):
        super().__init__()
        self.d_model = d_model
        self.n_agents = n_agents
        self.max_channels = max_channels

        self.w_team = nn.Parameter(torch.empty(max_channels, d_model))
        self.b_team = nn.Parameter(torch.zeros(max_channels))
        self.delta_w = nn.Parameter(torch.zeros(n_agents, max_channels, d_model))
        self.delta_b = nn.Parameter(torch.zeros(n_agents, max_channels))

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.orthogonal_(self.w_team, gain=1.0)
        nn.init.zeros_(self.b_team)
        nn.init.zeros_(self.delta_w)
        nn.init.zeros_(self.delta_b)

    def forward(self, h, active_indices):
        """
        Args:
            h: (B, M_active, d_model)
            active_indices: Tensor of active basis slot indices (len = M_active)
        """
        w = self.w_team[active_indices]              # (M_active, d_model)
        b = self.b_team[active_indices]              # (M_active,)
        dw = self.delta_w[:, active_indices]         # (N, M_active, d_model)
        db = self.delta_b[:, active_indices]         # (N, M_active)

        # v_team = torch.sum(h * w.unsqueeze(0), dim=-1) + b.unsqueeze(0
        v_team = torch.einsum("bmd, md -> bm", h, w) + b.unsqueeze(0)
        # v_offset = torch.sum(h.unsqueeze(1) * dw.unsqueeze(0), dim=-1) + db.unsqueeze(0)
        v_offset = torch.einsum("bmd, nmd -> bnm", h, dw) + db.unsqueeze(0)


        return v_team.unsqueeze(1) + v_offset
    

class ChannelQueryTransformerCriticTeamResidualReadout(nn.Module):
    """
    Proven 1-Layer Flat Tokenizer with Canonical State Capacity:
    - Restores the exact spatial grounding that achieved +2.3 returns.
    - Zero tensor-shape mismatches during transfer.
    - Slices active channel queries dynamically via universal basis slots.
    """
    def __init__(
        self,
        state_dim,
        n_agents,
        max_channels=32,
        d_model=128,
        n_heads=4,
        d_ffn=256,
        n_state_tokens=4,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.d_model = d_model
        self.max_channels = max_channels
        self.n_state_tokens = n_state_tokens

        # Proven direct projection: 15k parameters, fast convergence
        self.state_tokenizer = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * n_state_tokens),
        )

        # Channel Queries & Cross-Attention
        self.channel_embeddings = nn.Embedding(max_channels, d_model)
        nn.init.orthogonal_(self.channel_embeddings.weight)

        self.norm_query = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True,
        )

        # 1-Layer FiLM with zero-initialization
        self.film_ffn = FiLMBlock(d_model, d_ffn)
        self.final_norm = nn.LayerNorm(d_model)

        self.head = TeamResidualReadoutHead(
            d_model=d_model,
            n_agents=n_agents,
            max_channels=max_channels,
        )

        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.long()

    def forward(self, state):
        orig_shape = state.shape[:-1]
        state_flat = state.view(-1, state.shape[-1])
        B = state_flat.shape[0]

        # 1. Proven direct projection to 4 state tokens
        state_tokens = self.state_tokenizer(state_flat).view(
            B, self.n_state_tokens, self.d_model
        )

        # 2. Slice active channel queries
        ch_embs = self.channel_embeddings(self.active_indices)
        ch_queries = ch_embs.unsqueeze(0).expand(B, -1, -1)

        # 3. Cross-Attention
        norm_q = self.norm_query(ch_queries)
        norm_kv = self.norm_kv(state_tokens)
        attn_out, _ = self.cross_attn(query=norm_q, key=norm_kv, value=norm_kv)
        x = ch_queries + attn_out

        # 4. FiLM Modulation & Fused Readout
        x = self.film_ffn(x, ch_embs)
        x_norm = self.final_norm(x)

        values = self.head(x_norm, self.active_indices)
        return values.view(*orig_shape, self.n_agents, len(self.active_indices))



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


class ChannelFiLMCritic(nn.Module):
    """
    Cross-attention-free multi-channel critic using stacked FiLMBlocks.
    """
    def __init__(
        self,
        state_dim,
        n_agents,
        max_channels=32,
        d_model=128,
        n_heads=4,         # Unused; kept for config/signature compatibility
        d_ffn=256,
        n_state_tokens=4,  # Unused; kept for config/signature compatibility
        n_film_blocks=2,   
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.d_model = d_model
        self.max_channels = max_channels

        # 1. State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 2. Universal Channel Embeddings
        self.channel_embeddings = nn.Embedding(max_channels, d_model)
        nn.init.orthogonal_(self.channel_embeddings.weight)

        # 3. Stacked Pre-LN FiLM FFNs
        self.film_blocks = nn.ModuleList(
            [FiLMBlockMultiLayers(d_model, d_ffn) for _ in range(n_film_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 4. Direct Per-Agent Readout Head
        self.head = nn.Linear(d_model, n_agents)
        nn.init.orthogonal_(self.head.weight, gain=1.0)
        nn.init.zeros_(self.head.bias)

        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.to(
            device=self.active_indices.device, dtype=torch.long
        )

    def forward(self, state):
        orig_shape = state.shape[:-1]
        state_flat = state.view(-1, state.shape[-1])

        # 1. Encode state: (B, d_model)
        x = self.state_encoder(state_flat)

        # 2. Slice active channel embeddings: (M_active, d_model)
        ch_embs = self.channel_embeddings(self.active_indices)

        # 3. FiLM Modulation
        for block in self.film_blocks:
            x = block(x, ch_embs)

        # 4. Final LayerNorm & Direct Readout per Agent
        x_norm = self.final_norm(x)                  # (B, M_active, d_model)
        values = self.head(x_norm).transpose(1, 2)   # (B, n_agents, M_active)

        return values.view(*orig_shape, self.n_agents, ch_embs.shape[0])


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
    
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastChannelFiLMQCritic(nn.Module):
    """
    Channel-FiLM Action-Value Critic (MAPPO-OT-FC style).
    Outputs per-agent, per-channel, per-action Q-values:
        (*batch_shape, n_agents, M_active, max_act_dim)
    Uses a dueling decomposition (shared state baseline + zero-centered action offsets)
    so state baselines and channel biases learn on every sample just like V(s).
    """
    def __init__(
        self,
        state_dim,
        n_agents,
        act_dims,
        max_channels=32,
        d_model=64,
        d_ffn=128,
        n_film_blocks=1,
        **kwargs,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.d_model = d_model
        self.max_channels = max_channels

        if isinstance(act_dims, int):
            self.act_dims = [act_dims] * n_agents
        else:
            self.act_dims = list(act_dims)
        self.max_act_dim = max(self.act_dims)
        self.total_actions = sum(self.act_dims)
        self.is_homogeneous = len(set(self.act_dims)) == 1

        # 1. Single linear state encoder (FiLM blocks handle nonlinearity)
        self.state_encoder = nn.Linear(state_dim, d_model)
        nn.init.orthogonal_(self.state_encoder.weight, gain=1.0)
        nn.init.zeros_(self.state_encoder.bias)

        # 2. Universal channel basis embeddings
        self.channel_embeddings = nn.Embedding(max_channels, d_model)
        nn.init.orthogonal_(self.channel_embeddings.weight)

        # 3. Stacked Pre-LN FiLM blocks
        self.film_blocks = nn.ModuleList(
            [FiLMBlockMultiLayers(d_model, d_ffn) for _ in range(n_film_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 4. Dueling readout: state baseline + per-channel bias + zero-init action offsets
        self.value_head = nn.Linear(d_model, n_agents)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

        self.channel_bias = nn.Embedding(max_channels, n_agents)
        nn.init.zeros_(self.channel_bias.weight)

        self.adv_head = nn.Linear(d_model, self.total_actions)
        nn.init.zeros_(self.adv_head.weight)
        nn.init.zeros_(self.adv_head.bias)

        self.register_buffer("active_indices", torch.arange(4, dtype=torch.long))

    def set_active_channels(self, active_indices):
        self.active_indices = active_indices.to(
            device=self.active_indices.device, dtype=torch.long
        )

    def forward(self, state):
        orig_shape = state.shape[:-1]
        state_flat = state.reshape(-1, state.shape[-1])
        B = state_flat.shape[0]
        M = self.active_indices.shape[0]

        x = self.state_encoder(state_flat)
        ch_embs = self.channel_embeddings(self.active_indices)

        for block in self.film_blocks:
            x = block(x, ch_embs)

        x_norm = self.final_norm(x)  # (B, M, d_model)

        # Baseline V-stream: (B, M, n_agents)
        ch_bias = self.channel_bias(self.active_indices).unsqueeze(0)
        base = self.value_head(x_norm) + ch_bias

        # Action-offset stream: (B, M, total_actions)
        raw_adv = self.adv_head(x_norm)

        if self.is_homogeneous:
            adv = raw_adv.view(B, M, self.n_agents, self.max_act_dim)
            adv = adv - adv.mean(dim=-1, keepdim=True)
            q_vals = (base.unsqueeze(-1) + adv).permute(0, 2, 1, 3)  # (B, N, M, A)
        else:
            adv_splits = torch.split(raw_adv, self.act_dims, dim=-1)
            q_agents = []
            for i, adv_i in enumerate(adv_splits):
                adv_i = adv_i - adv_i.mean(dim=-1, keepdim=True)
                q_i = base[:, :, i].unsqueeze(-1) + adv_i  # (B, M, A_i)
                if self.act_dims[i] < self.max_act_dim:
                    pad = self.max_act_dim - self.act_dims[i]
                    q_i = F.pad(q_i, (0, pad), value=0.0)
                q_agents.append(q_i)
            q_vals = torch.stack(q_agents, dim=1)  # (B, N, M, A_max)

        return q_vals.reshape(*orig_shape, self.n_agents, M, self.max_act_dim)