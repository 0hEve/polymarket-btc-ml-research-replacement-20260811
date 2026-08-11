"""
models/cnn_lstm_model.py — CNN-LSTM hybrid sequence model.

Architecture:
  - Input dropout
  - Two Conv1d layers (kernel=3, causal left-padding) extract local microstructure
    patterns from raw feature sequences without any lookahead.
  - LSTM processes the convolved feature map for sequential context.
  - LayerNorm after LSTM for distribution-shift robustness.
  - Last LSTM timestep -> FC head (Linear(96->32) -> GELU -> Dropout -> Linear(32->1))

Same external interface as SequenceModel (forward returns [batch, 1] logit).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CNNLSTMModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        num_layers: int = 1,
        dropout: float = 0.5,
        use_attention: bool = True,   # accepted for API compat; LSTM uses last timestep
        use_dual_output: bool = False,
    ):
        super().__init__()
        self.use_dual_output = use_dual_output

        self.input_drop = nn.Dropout(p=dropout)

        # Causal CNN: padding=0 + manual F.pad(left=2) keeps sequence length unchanged
        # without looking ahead (kernel_size=3 → pad kernel_size-1=2 on left only).
        cnn_channels = hidden_dim
        self.cnn_conv1 = nn.Conv1d(input_dim, cnn_channels, kernel_size=3, padding=0)
        self.cnn_act1  = nn.GELU()
        self.cnn_drop1 = nn.Dropout(p=dropout * 0.5)
        self.cnn_conv2 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=0)
        self.cnn_act2  = nn.GELU()
        self.cnn_drop2 = nn.Dropout(p=dropout * 0.5)

        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.lstm_norm = nn.LayerNorm(hidden_dim)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, input_dim]
        x = self.input_drop(x)

        # CNN expects [batch, channels, seq_len]
        x_t = x.transpose(1, 2)

        # Causal conv 1: pad left by (kernel_size - 1) = 2 steps
        x_t = F.pad(x_t, (2, 0))
        x_t = self.cnn_conv1(x_t)
        x_t = self.cnn_act1(x_t)
        x_t = self.cnn_drop1(x_t)

        # Causal conv 2
        x_t = F.pad(x_t, (2, 0))
        x_t = self.cnn_conv2(x_t)
        x_t = self.cnn_act2(x_t)
        cnn_out = self.cnn_drop2(x_t)

        cnn_out = cnn_out.transpose(1, 2)         # [batch, seq_len, cnn_channels]

        lstm_out, _ = self.lstm(cnn_out)          # [batch, seq_len, hidden_dim]
        lstm_out = self.lstm_norm(lstm_out)

        # Use last timestep (no attention; CNN already captures local patterns)
        pooled = lstm_out[:, -1, :]               # [batch, hidden_dim]
        return self.fc(pooled)
