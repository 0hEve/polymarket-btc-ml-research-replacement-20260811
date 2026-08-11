from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class HyperparamConfig:
    learning_rate: float
    weight_decay: float
    hidden_dims: List[int]
    dropout: float


BASELINE_CONFIG = HyperparamConfig(
    learning_rate=1e-3,
    weight_decay=1e-5,
    hidden_dims=[128, 64],
    dropout=0.1,
)
