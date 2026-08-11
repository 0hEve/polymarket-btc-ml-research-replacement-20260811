"""
hourly/feature_eng_1h.py — Per-bin feature engineering for 1-hour Binance grids.

Computes 40 features per 10-second bin across 360 bins (= 1 hour).
Raw price levels are excluded (same principle as _PRICE_EXCLUDE in training/train.py).
Only deltas, ratios, and normalized values are allowed as model inputs.

Entry point:
    build_feature_grid(ticks, n_steps=360, grid_ms=10000) -> np.ndarray  # [360, 40]
    FEATURE_COLUMNS: list[str]                                            # column names
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from NN_Poly_bot.hourly.data_loader_1h import resample_1h_ticks_to_grid, GRID_MS, N_STEPS


# ── Feature column names (40 features) ────────────────────────────────────────

FEATURE_COLUMNS: list[str] = [
    # Price relatives (6)
    "vwap_rel",          # vwap / hour_open - 1  (relative to hour open)
    "open_rel",          # open / hour_open - 1
    "close_rel",         # close / hour_open - 1
    "high_rel",          # high / hour_open - 1
    "low_rel",           # low / hour_open - 1
    "range_over_vwap",   # (high - low) / vwap
    # Volume (5)
    "vol_btc_norm",      # vol_btc / mean_vol (rolling 10-bin mean)
    "vol_usd_norm",      # vol_usd / mean_vol_usd
    "buy_vol_norm",
    "sell_vol_norm",
    "buy_ratio",         # buy_vol / (buy_vol + sell_vol + eps)
    # Activity (3)
    "tick_count_norm",   # tick_count / mean_tick_count (rolling 10)
    "log_tick_count",    # log1p(tick_count)
    "avg_trade_size",    # vol_btc / (tick_count + eps)
    # Returns (4)
    "return_1",          # close[t] / close[t-1] - 1
    "return_3",          # close[t] / close[t-3] - 1
    "return_5",          # close[t] / close[t-5] - 1
    "return_10",         # close[t] / close[t-10] - 1
    # Volatility (3)
    "return_vol_5",      # std of return_1 over past 5 bins
    "return_vol_10",     # std of return_1 over past 10 bins
    "range_vol_5",       # std of range_over_vwap over past 5 bins
    # Order flow (4)
    "net_flow",          # buy_vol - sell_vol (normalized by total vol)
    "cum_net_flow",      # cumsum of net_flow from hour start
    "vpin_10",           # volume-synchronized prob of informed trading (10-bin)
    "vpin_20",           # vpin with 20-bin window
    # Microstructure (3)
    "trade_imbalance",   # |buy_vol - sell_vol| / (buy_vol + sell_vol + eps)
    "large_trade_ratio", # vol_btc per tick (proxy for avg trade size / rolling mean)
    "median_trade_size", # avg_trade_size / rolling mean avg_trade_size (10 bins)
    # Momentum (3)
    "momentum_5",        # vwap[t] / vwap[t-5] - 1
    "momentum_10",       # vwap[t] / vwap[t-10] - 1
    "price_acceleration",# return_1[t] - return_1[t-3]
    # Time (2)
    "time_elapsed_frac", # step / (n_steps - 1)
    "time_remaining_frac",
    # Calendar (4)
    "hour_utc_sin",      # sin(2π * hour_utc / 24)
    "hour_utc_cos",
    "dow_sin",           # sin(2π * day_of_week / 7)
    "dow_cos",
    # Derived (3)
    "btc_delta",         # (vwap - vwap_0) / vwap_0  (cumulative change from hour open)
    "log_volume_roc",    # log1p(vol_btc[t]) - log1p(vol_btc[t-1])
    "volume_roc_5",      # vol_btc[t] / mean(vol_btc[t-5:t]) - 1
]

N_FEATURES: int = len(FEATURE_COLUMNS)  # 40
assert N_FEATURES == 40, f"Expected 40 features, got {N_FEATURES}"


def build_feature_grid(
    ticks: list[dict],
    n_steps: int = N_STEPS,
    grid_ms: int = GRID_MS,
    unix_ts: Optional[int] = None,
) -> np.ndarray:
    """Build the 360×40 feature matrix for one 1-hour Binance window.

    Args:
        ticks:    Raw trade ticks (list of dicts with t, price, volume, is_sell).
        n_steps:  Number of bins (default 360).
        grid_ms:  Bin width in milliseconds (default 10000).
        unix_ts:  Unix timestamp of hour start (seconds); used for calendar features.
                  If None, calendar features are set to 0.

    Returns:
        np.ndarray of shape [n_steps, 40] (float32).
    """
    grid = resample_1h_ticks_to_grid(ticks, grid_ms=grid_ms, n_steps=n_steps)
    return _compute_features(grid, n_steps=n_steps, unix_ts=unix_ts)


def _safe_div(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return a / (b + eps)


def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    """Per-element rolling std with min_periods=2."""
    out = np.zeros_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        sub = arr[lo : i + 1]
        if len(sub) >= 2:
            out[i] = float(np.std(sub, ddof=0))
        else:
            out[i] = 0.0
    return out


def _rolling_mean(arr: np.ndarray, window: int, min_val: float = 1e-8) -> np.ndarray:
    """Per-element rolling mean, floored at min_val to avoid division by zero."""
    out = np.zeros(len(arr))
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        sub = arr[lo : i + 1]
        out[i] = max(float(np.mean(sub)), min_val)
    return out


def _compute_features(grid: pd.DataFrame, n_steps: int = N_STEPS, unix_ts: Optional[int] = None) -> np.ndarray:
    """Compute features from a pre-resampled grid DataFrame.

    Returns np.ndarray [n_steps, 40] float32.
    """
    vwap       = grid["vwap"].values.astype(np.float64)
    open_p     = grid["open"].values.astype(np.float64)
    close_p    = grid["close"].values.astype(np.float64)
    high_p     = grid["high"].values.astype(np.float64)
    low_p      = grid["low"].values.astype(np.float64)
    vol_btc    = grid["vol_btc"].values.astype(np.float64)
    vol_usd    = grid["vol_usd"].values.astype(np.float64)
    buy_vol    = grid["buy_vol"].values.astype(np.float64)
    sell_vol   = grid["sell_vol"].values.astype(np.float64)
    tick_count = grid["tick_count"].values.astype(np.float64)

    T = n_steps
    eps = 1e-8

    # ── Reference price (hour open) ───────────────────────────────────────────
    # Use the first non-zero vwap as hour_open; fall back to global mean
    nonzero_idx = np.nonzero(vwap)[0]
    hour_open = float(vwap[nonzero_idx[0]]) if len(nonzero_idx) else float(np.mean(vwap) + eps)
    if hour_open < eps:
        hour_open = float(np.mean(vwap[vwap > 0])) if np.any(vwap > 0) else 1.0

    # ── Price relatives ───────────────────────────────────────────────────────
    vwap_rel          = _safe_div(vwap - hour_open, hour_open)
    open_rel          = _safe_div(open_p - hour_open, hour_open)
    close_rel         = _safe_div(close_p - hour_open, hour_open)
    high_rel          = _safe_div(high_p - hour_open, hour_open)
    low_rel           = _safe_div(low_p - hour_open, hour_open)
    range_over_vwap   = _safe_div(high_p - low_p, vwap)

    # ── Volume normalization (rolling 10-bin mean) ────────────────────────────
    mean_vol     = _rolling_mean(vol_btc, 10, min_val=eps)
    mean_vol_usd = _rolling_mean(vol_usd, 10, min_val=eps)
    mean_buy     = _rolling_mean(buy_vol, 10, min_val=eps)
    mean_sell    = _rolling_mean(sell_vol, 10, min_val=eps)
    vol_btc_norm  = _safe_div(vol_btc, mean_vol)
    vol_usd_norm  = _safe_div(vol_usd, mean_vol_usd)
    buy_vol_norm  = _safe_div(buy_vol, mean_buy)
    sell_vol_norm = _safe_div(sell_vol, mean_sell)
    buy_ratio     = _safe_div(buy_vol, buy_vol + sell_vol)

    # ── Activity ──────────────────────────────────────────────────────────────
    mean_tick  = _rolling_mean(tick_count, 10, min_val=eps)
    tick_count_norm = _safe_div(tick_count, mean_tick)
    log_tick_count  = np.log1p(tick_count)
    avg_trade_size  = _safe_div(vol_btc, tick_count)

    # ── Returns (close-to-close) ──────────────────────────────────────────────
    def _lagged_return(arr: np.ndarray, lag: int) -> np.ndarray:
        out = np.zeros(T)
        for i in range(lag, T):
            prev = arr[i - lag]
            if abs(prev) > eps:
                out[i] = (arr[i] - prev) / abs(prev)
        return out

    return_1  = _lagged_return(close_p, 1)
    return_3  = _lagged_return(close_p, 3)
    return_5  = _lagged_return(close_p, 5)
    return_10 = _lagged_return(close_p, 10)

    # ── Volatility ────────────────────────────────────────────────────────────
    return_vol_5  = _rolling_std(return_1, 5)
    return_vol_10 = _rolling_std(return_1, 10)
    range_vol_5   = _rolling_std(range_over_vwap, 5)

    # ── Order flow ────────────────────────────────────────────────────────────
    total_vol       = buy_vol + sell_vol
    net_flow_raw    = buy_vol - sell_vol
    net_flow        = _safe_div(net_flow_raw, total_vol + eps)
    cum_net_flow    = np.cumsum(net_flow) / T  # normalized by total steps

    def _vpin(window: int) -> np.ndarray:
        """Simplified VPIN: |net_buy - net_sell| / total_vol in window."""
        out = np.zeros(T)
        for i in range(T):
            lo = max(0, i - window + 1)
            b_sum = buy_vol[lo : i + 1].sum()
            s_sum = sell_vol[lo : i + 1].sum()
            t_sum = b_sum + s_sum
            out[i] = abs(b_sum - s_sum) / (t_sum + eps)
        return out

    vpin_10 = _vpin(10)
    vpin_20 = _vpin(20)

    # ── Microstructure ────────────────────────────────────────────────────────
    trade_imbalance  = _safe_div(np.abs(net_flow_raw), total_vol + eps)
    large_trade_ratio = _safe_div(avg_trade_size, _rolling_mean(avg_trade_size, 10, min_val=eps))
    median_trade_size = _safe_div(avg_trade_size, _rolling_mean(avg_trade_size, 10, min_val=eps))

    # ── Momentum ──────────────────────────────────────────────────────────────
    def _lagged_vwap_return(lag: int) -> np.ndarray:
        out = np.zeros(T)
        for i in range(lag, T):
            prev = vwap[i - lag]
            if abs(prev) > eps:
                out[i] = (vwap[i] - prev) / abs(prev)
        return out

    momentum_5  = _lagged_vwap_return(5)
    momentum_10 = _lagged_vwap_return(10)

    price_acceleration = np.zeros(T)
    for i in range(3, T):
        price_acceleration[i] = return_1[i] - return_1[i - 3]

    # ── Time features ─────────────────────────────────────────────────────────
    steps = np.arange(T, dtype=np.float64)
    time_elapsed_frac   = steps / max(T - 1, 1)
    time_remaining_frac = 1.0 - time_elapsed_frac

    # ── Calendar features ─────────────────────────────────────────────────────
    if unix_ts is not None and unix_ts > 0:
        import datetime
        dt = datetime.datetime.utcfromtimestamp(unix_ts)
        hour_utc = dt.hour
        dow      = dt.weekday()  # 0=Mon, 6=Sun
    else:
        hour_utc = 0
        dow      = 0

    hour_utc_sin = math.sin(2 * math.pi * hour_utc / 24)
    hour_utc_cos = math.cos(2 * math.pi * hour_utc / 24)
    dow_sin      = math.sin(2 * math.pi * dow / 7)
    dow_cos      = math.cos(2 * math.pi * dow / 7)

    hour_utc_sin_arr = np.full(T, hour_utc_sin)
    hour_utc_cos_arr = np.full(T, hour_utc_cos)
    dow_sin_arr      = np.full(T, dow_sin)
    dow_cos_arr      = np.full(T, dow_cos)

    # ── Derived ───────────────────────────────────────────────────────────────
    btc_delta     = _safe_div(vwap - hour_open, abs(hour_open))
    log_volume_roc = np.zeros(T)
    for i in range(1, T):
        log_volume_roc[i] = math.log1p(vol_btc[i]) - math.log1p(vol_btc[i - 1])

    # volume_roc_5: vol_btc[t] / mean(vol_btc[t-5:t]) - 1
    vol_mean_5 = _rolling_mean(vol_btc, 5, min_val=eps)
    volume_roc_5 = _safe_div(vol_btc, vol_mean_5) - 1.0

    # ── Stack all features ────────────────────────────────────────────────────
    feature_arrays = [
        vwap_rel, open_rel, close_rel, high_rel, low_rel, range_over_vwap,  # 6
        vol_btc_norm, vol_usd_norm, buy_vol_norm, sell_vol_norm, buy_ratio,  # 5
        tick_count_norm, log_tick_count, avg_trade_size,                     # 3
        return_1, return_3, return_5, return_10,                             # 4
        return_vol_5, return_vol_10, range_vol_5,                            # 3
        net_flow, cum_net_flow, vpin_10, vpin_20,                            # 4
        trade_imbalance, large_trade_ratio, median_trade_size,               # 3
        momentum_5, momentum_10, price_acceleration,                         # 3
        time_elapsed_frac, time_remaining_frac,                              # 2
        hour_utc_sin_arr, hour_utc_cos_arr, dow_sin_arr, dow_cos_arr,        # 4
        btc_delta, log_volume_roc, volume_roc_5,                             # 3
    ]
    # Total = 6+5+3+4+3+4+3+3+2+4+3 = 40

    mat = np.column_stack(feature_arrays)  # [T, 40]

    # Replace inf / nan with 0
    mat = np.where(np.isfinite(mat), mat, 0.0)

    return mat.astype(np.float32)
