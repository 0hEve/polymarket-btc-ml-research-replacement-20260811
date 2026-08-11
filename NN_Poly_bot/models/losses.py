from __future__ import annotations

import torch
from torch import nn


def bce_loss() -> nn.Module:
    return nn.BCELoss()


def brier_score(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Brier score = mean squared error for probabilities.
    """
    return torch.mean((preds - targets) ** 2)
