from __future__ import annotations

import torch


def accuracy(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    with torch.no_grad():
        binary = (preds >= threshold).float()
        correct = (binary == targets).float().mean()
    return float(correct)
