"""
binance_5m/feature_eng_5m.py — Per-bin feature engineering for 5-minute Binance grids.

Computes 40 features per 1-second bin across 300 bins (= 5 minutes).
Feature set is identical to hourly/feature_eng_1h.py — only the time constants
differ (1s bins vs 10s bins, 300 steps vs 360 steps).

Entry point:
    build_feature_grid_5m(ticks, unix_ts) -> np.ndarray  # [300, 40]
    FEATURE_COLUMNS: list[str]                           # 40 column names
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# Re-export feature column names from the 1h system (identical feature set).
from NN_Poly_bot.hourly.feature_eng_1h import (
    FEATURE_COLUMNS,
    N_FEATURES,
    _compute_features,  # shared feature computation kernel
)
from NN_Poly_bot.binance_5m.data_loader_5m import (
    resample_5m_ticks_to_grid,
    GRID_MS,
    N_STEPS,
)


def build_feature_grid_5m(
    ticks: list[dict],
    n_steps: int = N_STEPS,
    grid_ms: int = GRID_MS,
    unix_ts: Optional[int] = None,
) -> np.ndarray:
    """Build the 300×40 feature matrix for one 5-minute Binance window.

    Args:
        ticks:    Raw trade ticks (t in ms from window start, 0-299999).
        n_steps:  Number of bins (default 300).
        grid_ms:  Bin width in milliseconds (default 1000 = 1s).
        unix_ts:  Unix timestamp of window start (seconds); used for calendar
                  features. If None, calendar features are set to 0.

    Returns:
        np.ndarray of shape [n_steps, 40] (float32).

    Note: The feature kernel uses the same rolling window bin counts as the 1h
    system (e.g. vpin_10 = 10 bins = 10s at 1s resolution vs 100s at 10s
    resolution). The model learns the appropriate timescale from training data.
    """
    grid = resample_5m_ticks_to_grid(ticks, grid_ms=grid_ms, n_steps=n_steps)
    return _compute_features(grid, n_steps=n_steps, unix_ts=unix_ts)
