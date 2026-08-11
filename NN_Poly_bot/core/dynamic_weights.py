"""
core/dynamic_weights.py — EWMA-based dynamic ensemble weighting.

Used by the paper trader to up-weight ensemble members that have recently
performed well (lower log-loss) and down-weight those performing poorly.

The backtester is NOT affected — it uses static equal weights for
reproducibility when replaying historical data.

Usage:
    weighter = EWMAModelWeighter(n_models=7, alpha=0.1)
    # After each resolved trade, update all members' losses:
    weighter.update(member_losses=[0.3, 0.4, 0.2, ...])
    # Before inference, get the weights:
    weights = weighter.get_weights()  # numpy array summing to 1.0
"""
from __future__ import annotations

import numpy as np


class EWMAModelWeighter:
    """
    Tracks per-model rolling log-loss via exponential weighted moving average
    and returns softmax-normalised inverse-loss weights.

    Args:
        n_models:  Number of ensemble members.
        alpha:     EWMA smoothing factor (0 < alpha <= 1).
                   alpha=0.1 means recent history is weighted but slowly adapts.
                   alpha=1.0 means use only the most recent loss (no memory).
        init_loss: Initial loss estimate (neutral starting point).
    """

    def __init__(self, n_models: int, alpha: float = 0.1, init_loss: float = 0.693):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.n_models = n_models
        self.alpha = alpha
        # Initialise all members at the same neutral loss (log(2) ≈ 0.693 for random binary)
        self._ewma_loss = np.full(n_models, init_loss, dtype=np.float64)

    def update(self, member_losses: list[float] | np.ndarray) -> None:
        """Update EWMA losses for all members after observing new per-member losses.

        Args:
            member_losses: Per-member loss values for the latest resolved trade.
                           Length must equal n_models.
        """
        losses = np.asarray(member_losses, dtype=np.float64)
        if len(losses) != self.n_models:
            return  # silently skip on size mismatch (e.g. during transition)
        self._ewma_loss = (1.0 - self.alpha) * self._ewma_loss + self.alpha * losses

    def get_weights(self) -> np.ndarray:
        """Return softmax-normalised inverse-loss weights summing to 1.0.

        Lower loss -> higher weight.  Softmax prevents any single model from
        dominating completely even if it temporarily appears best.
        """
        inv_loss = 1.0 / (self._ewma_loss + 1e-8)
        # Softmax for smooth, bounded weights
        shifted = inv_loss - inv_loss.max()
        exp_vals = np.exp(shifted)
        return exp_vals / exp_vals.sum()

    def reset(self, init_loss: float = 0.693) -> None:
        """Reset all weights to equal (e.g. at start of a new market)."""
        self._ewma_loss[:] = init_loss

    @property
    def ewma_losses(self) -> np.ndarray:
        return self._ewma_loss.copy()
