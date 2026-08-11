"""
models/tcn_model.py — Temporal Convolutional Network (TCN) sequence model.

Architecture:
  - Input projection: Linear(input_dim -> hidden_dim)
  - 3 dilated causal residual blocks, dilations [1, 2, 4], kernel_size=3
    Receptive field = 1 + (kernel_size-1) * sum(dilations) = 1 + 2*7 = 15 >= seq_len=12
  - GroupNorm(1, channels) after each conv (instance norm; seq-length-agnostic)
  - Global mean-pool over time
  - FC head: Linear(hidden_dim -> 32) -> GELU -> Dropout -> Linear(32 -> 1)

Same external interface as SequenceModel (forward returns [batch, 1] logit).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class _CausalResidualBlock(nn.Module):
    """Dilated causal conv residual block with GroupNorm."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        # Causal padding: pad only on the left so output is same length as input
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, channels, seq_len]
        residual = x

        # Causal padding: zero-pad the left side only
        out = F.pad(x, (self.pad, 0))
        out = self.conv1(out)
        out = self.norm1(out)
        out = F.gelu(out)
        out = self.dropout(out)

        out = F.pad(out, (self.pad, 0))
        out = self.conv2(out)
        out = self.norm2(out)
        out = F.gelu(out)
        out = self.dropout(out)

        return out + residual


class TCNModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 1,   # accepted for API compat; ignored (depth is fixed)
        dropout: float = 0.5,
        use_attention: bool = True,   # accepted for API compat; ignored
        use_dual_output: bool = False,
    ):
        super().__init__()
        self.use_dual_output = use_dual_output

        self.input_drop = nn.Dropout(p=dropout)
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        dilations = [1, 2, 4]
        self.tcn_blocks = nn.ModuleList([
            _CausalResidualBlock(hidden_dim, kernel_size=3, dilation=d, dropout=dropout)
            for d in dilations
        ])

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, input_dim]
        x = self.input_drop(x)
        x = self.input_proj(x)           # [batch, seq_len, hidden_dim]
        x = x.transpose(1, 2)            # [batch, hidden_dim, seq_len]

        for block in self.tcn_blocks:
            x = block(x)

        # Global mean-pool over time -> [batch, hidden_dim]
        pooled = x.mean(dim=2)
        return self.fc(pooled)
