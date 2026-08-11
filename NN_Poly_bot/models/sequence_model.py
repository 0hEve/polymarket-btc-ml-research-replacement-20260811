from __future__ import annotations

import torch
from torch import nn


class TemporalAttention(nn.Module):
    """Multi-head attention over LSTM timesteps, followed by mean-pooling."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, hidden_dim]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        # Mean-pool over timesteps -> [batch, hidden_dim]
        return x.mean(dim=1)


class SequenceModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_attention: bool = False,
        use_dual_output: bool = False,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.use_dual_output = use_dual_output

        # Input dropout: masks input features before LSTM, giving regularization even
        # with num_layers=1 (where lstm.dropout=0.0 has no effect).
        self.input_drop = nn.Dropout(p=dropout)

        # LSTM processes the [batch, sequence, features]
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # LayerNorm after LSTM: normalizes hidden states so the FC head sees a consistent
        # distribution regardless of market-specific magnitude shifts. This is the primary
        # fix for the val→test accuracy gap caused by temporal distribution shift.
        self.lstm_norm = nn.LayerNorm(hidden_dim)

        if use_attention:
            self.attention = TemporalAttention(hidden_dim, dropout=dropout)
        else:
            self.attention = None

        if use_dual_output:
            # Shared trunk: hidden_dim → 32 with GELU
            self.fc_shared = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # Direction head: 32 → 1 logit (P_YES)
            self.fc_direction = nn.Linear(32, 1)
            # Sizing head: 32 → 1, sigmoid maps to [0.1, 2.0]
            self.fc_sizing = nn.Linear(32, 1)
            self.fc = None
        elif use_attention:
            # FC head: hidden_dim → 32 → 1 (simpler than before to reduce overfitting)
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )
            self.fc_shared = None
            self.fc_direction = None
            self.fc_sizing = None
        else:
            # Original architecture: take last hidden state
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1)
            )
            self.fc_shared = None
            self.fc_direction = None
            self.fc_sizing = None

    def forward(self, x: torch.Tensor):
        # x shape: [batch_size, seq_len, input_dim]
        x = self.input_drop(x)
        lstm_out, _ = self.lstm(x)
        # Normalize hidden states across hidden_dim for distribution-shift robustness
        lstm_out = self.lstm_norm(lstm_out)

        if self.use_attention and self.attention is not None:
            # Attend over all timesteps, then mean-pool
            pooled = self.attention(lstm_out)
        else:
            # Original: use the very last time step
            pooled = lstm_out[:, -1, :]

        if self.use_dual_output:
            shared = self.fc_shared(pooled)
            direction_logit = self.fc_direction(shared)          # [batch, 1]
            sizing_raw = self.fc_sizing(shared)
            # sigmoid * 1.9 + 0.1 maps to [0.1, 2.0]
            sizing_factor = torch.sigmoid(sizing_raw) * 1.9 + 0.1  # [batch, 1]
            return direction_logit, sizing_factor

        # shape: [batch_size, 1]
        return self.fc(pooled)
