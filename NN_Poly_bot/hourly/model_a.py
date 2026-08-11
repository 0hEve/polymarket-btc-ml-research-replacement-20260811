"""
hourly/model_a.py — Model A architectures for 1-hour BTC prediction.

Three architectures for the 5-member ensemble:
  - tcn_transformer  : TCN extracts local microstructure, Transformer captures
                       hour-long dependencies. Primary architecture (3 seeds).
  - pure_tcn_deep    : 6 CausalResidualBlocks (dilations 1..32). Wider receptive
                       field for purely local pattern detection.
  - pure_transformer : 4-layer TransformerEncoder only. Captures global
                       dependencies without local inductive bias.

All architectures share:
  - forward(x: [batch, seq_len, input_dim]) -> [batch, 1]  (logit)
  - embed(x: [batch, seq_len, input_dim]) -> [batch, hidden_dim]  (for Model B)

Input: [batch, seq_len, ~40 features]
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Shared building blocks ─────────────────────────────────────────────────────

class _DropPath(nn.Module):
    """Stochastic Depth — randomly drops entire residual paths during training.

    Each residual connection has probability `drop_prob` of being skipped,
    forcing the network to not rely on any single computational path.
    At eval time, all paths are active (identity).
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        # Per-sample binary mask: shape [batch, 1, 1, ...]
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep, device=x.device, dtype=x.dtype))
        return x * mask / keep  # scale to preserve expected value


class _CausalResidualBlock(nn.Module):
    """Dilated causal conv residual block with GroupNorm and DropPath."""

    def __init__(self, channels: int, kernel_size: int, dilation: int,
                 dropout: float, drop_path: float = 0.0):
        super().__init__()
        self.pad   = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.drop  = nn.Dropout(p=dropout)
        self.drop_path = _DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.pad(x, (self.pad, 0))
        out = F.gelu(self.norm1(self.conv1(out)))
        out = self.drop(out)
        out = F.pad(out, (self.pad, 0))
        out = F.gelu(self.norm2(self.conv2(out)))
        out = self.drop(out)
        return residual + self.drop_path(out)


class _SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding, supports variable-length sequences."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, d_model]
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ── TCN-Transformer Hybrid ─────────────────────────────────────────────────────

class TCNTransformerModel(nn.Module):
    """TCN-Transformer hybrid for 1-hour BTC prediction.

    Architecture:
      Input dropout -> Linear projection (input_dim -> hidden_dim)
      -> 4 CausalResidualBlocks (dilations [1,2,4,8], kernel=3)
         Receptive field: 1 + 2*(1+2+4+8) = 31 steps (~15 min)
      -> Sinusoidal positional encoding
      -> 2-layer TransformerEncoder (4 heads, dim_feedforward=256)
      -> Global mean-pool -> [batch, hidden_dim]  <- embedding
      -> FC head: Linear(hidden_dim->64) -> GELU -> Dropout -> Linear(64->1)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        transformer_ff_dim: int = 256,
        tcn_dilations: list[int] | None = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        if tcn_dilations is None:
            tcn_dilations = [1, 2, 4, 8]

        # Linearly increasing drop-path rate per block (deeper blocks get dropped more)
        n_blocks = len(tcn_dilations) + transformer_layers
        dp_rates = [drop_path_rate * i / max(n_blocks - 1, 1) for i in range(n_blocks)]

        self.input_drop = nn.Dropout(p=dropout)
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.tcn_blocks = nn.ModuleList([
            _CausalResidualBlock(hidden_dim, kernel_size=3, dilation=d,
                                 dropout=dropout * 0.6, drop_path=dp_rates[bi])
            for bi, d in enumerate(tcn_dilations)
        ])

        self.pos_enc = _SinusoidalPositionalEncoding(hidden_dim, dropout=0.1)

        # Build transformer layers individually so each gets its own DropPath rate
        self.transformer_layers_list = nn.ModuleList()
        self.transformer_drop_paths  = nn.ModuleList()
        for ti in range(transformer_layers):
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=transformer_heads,
                dim_feedforward=transformer_ff_dim,
                dropout=dropout * 0.6,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer_layers_list.append(layer)
            self.transformer_drop_paths.append(
                _DropPath(dp_rates[len(tcn_dilations) + ti]))

        fc_dim = hidden_dim // 2
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 1),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Return the embedding vector before the classification head.

        x: [batch, seq_len, input_dim]
        returns: [batch, hidden_dim]
        """
        x = self.input_drop(x)
        x = self.input_proj(x)           # [batch, seq_len, hidden_dim]

        # TCN path: requires [batch, channels, seq_len]
        xt = x.transpose(1, 2)
        for block in self.tcn_blocks:
            xt = block(xt)
        x = xt.transpose(1, 2)          # [batch, seq_len, hidden_dim]

        # Transformer path with per-layer DropPath
        x = self.pos_enc(x)
        for tlayer, tdp in zip(self.transformer_layers_list, self.transformer_drop_paths):
            x = x + tdp(tlayer(x) - x)  # residual + drop_path(delta)

        # Global mean-pool over time
        return x.mean(dim=1)            # [batch, hidden_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embed(x))   # [batch, 1]


# ── Pure Deep TCN ─────────────────────────────────────────────────────────────

class PureTCNDeepModel(nn.Module):
    """Deep TCN with 6 blocks, dilations [1,2,4,8,16,32].

    Receptive field: 1 + 2*(1+2+4+8+16+32) = 127 steps (~63 min).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        dilations: list[int] | None = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        if dilations is None:
            dilations = [1, 2, 4, 8, 16, 32]

        dp_rates = [drop_path_rate * i / max(len(dilations) - 1, 1)
                    for i in range(len(dilations))]

        self.input_drop = nn.Dropout(p=dropout)
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.tcn_blocks = nn.ModuleList([
            _CausalResidualBlock(hidden_dim, kernel_size=3, dilation=d,
                                 dropout=dropout * 0.6, drop_path=dp_rates[bi])
            for bi, d in enumerate(dilations)
        ])

        fc_dim = hidden_dim // 2
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 1),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_drop(x)
        x = self.input_proj(x)
        x = x.transpose(1, 2)
        for block in self.tcn_blocks:
            x = block(x)
        return x.mean(dim=2)  # [batch, hidden_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embed(x))


# ── Pure Transformer ──────────────────────────────────────────────────────────

class PureTransformerModel(nn.Module):
    """Pure Transformer (4 layers, no TCN) for long-range dependency capture."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        n_layers: int = 4,
        n_heads: int = 4,
        ff_dim: int = 256,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.input_drop = nn.Dropout(p=dropout)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_enc    = _SinusoidalPositionalEncoding(hidden_dim, dropout=0.1)

        dp_rates = [drop_path_rate * i / max(n_layers - 1, 1)
                    for i in range(n_layers)]

        self.transformer_layers_list = nn.ModuleList()
        self.transformer_drop_paths  = nn.ModuleList()
        for ti in range(n_layers):
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=dropout * 0.6,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer_layers_list.append(layer)
            self.transformer_drop_paths.append(_DropPath(dp_rates[ti]))

        fc_dim = hidden_dim // 2
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, fc_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, 1),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_drop(x)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        for tlayer, tdp in zip(self.transformer_layers_list, self.transformer_drop_paths):
            x = x + tdp(tlayer(x) - x)
        return x.mean(dim=1)  # [batch, hidden_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embed(x))


# ── Registry ──────────────────────────────────────────────────────────────────

HOURLY_ARCH_REGISTRY: dict[str, type[nn.Module]] = {
    "tcn_transformer": TCNTransformerModel,
    "pure_tcn_deep":   PureTCNDeepModel,
    "pure_transformer": PureTransformerModel,
}

# Default 5-member ensemble plan
ENSEMBLE_PLAN: list[dict] = [
    {"arch": "tcn_transformer", "seed": 42},
    {"arch": "tcn_transformer", "seed": 1042},
    {"arch": "tcn_transformer", "seed": 2042},
    {"arch": "pure_tcn_deep",   "seed": 42},
    {"arch": "pure_transformer","seed": 42},
]


def build_model_a(
    arch: str,
    input_dim: int,
    hidden_dim: int = 128,
    dropout: float = 0.5,
    **kwargs,
) -> nn.Module:
    """Instantiate a Model A member by architecture name.

    Extra kwargs (e.g. transformer_layers, tcn_dilations, n_layers) are forwarded
    to the architecture constructor, enabling per-member config in 5m ensemble plans.
    """
    arch = arch.lower().strip()
    if arch not in HOURLY_ARCH_REGISTRY:
        raise ValueError(f"Unknown hourly arch: {arch!r}. Valid: {list(HOURLY_ARCH_REGISTRY)}")
    cls = HOURLY_ARCH_REGISTRY[arch]
    return cls(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout, **kwargs)
