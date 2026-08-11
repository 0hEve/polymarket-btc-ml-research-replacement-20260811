"""
models/gru_model.py — GRU-based sequence model.

Same external interface as SequenceModel (forward returns [batch, 1] logit).
GRU uses ~2/3 the parameters of LSTM and often trains faster on short sequences.
Reuses TemporalAttention from sequence_model.py for consistency.
"""
from __future__ import annotations

import torch
from torch import nn

from NN_Poly_bot.models.sequence_model import TemporalAttention


class GRUModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 1,
        dropout: float = 0.5,
        use_attention: bool = True,
        use_dual_output: bool = False,
    ):
        super().__init__()
        self.use_attention  = use_attention
        self.use_dual_output = use_dual_output

        self.input_drop = nn.Dropout(p=dropout)

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.gru_norm = nn.LayerNorm(hidden_dim)

        if use_attention:
            self.attention = TemporalAttention(hidden_dim, dropout=dropout)
        else:
            self.attention = None

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_drop(x)
        gru_out, _ = self.gru(x)
        gru_out = self.gru_norm(gru_out)

        if self.use_attention and self.attention is not None:
            pooled = self.attention(gru_out)
        else:
            pooled = gru_out[:, -1, :]

        return self.fc(pooled)
