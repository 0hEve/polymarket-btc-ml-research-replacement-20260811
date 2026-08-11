"""
binance_5m/data_loader_5m.py — Slice Binance 1h tick files into 5m windows.

Each 1h file is sliced into 12 five-minute windows (300s each = 300,000 ms).
Each window is resampled to a 300-step grid at 1-second resolution.

Data format (E:/btc_binance_1h_ticks/json_data/btc-updown-1h-{unix_ts}.json):
    {"slug": "btc-updown-1h-1577836800",
     "ticks": [{"t": 594, "price": 7195.24, "volume": 0.0015, "is_sell": True}, ...]}
    't' is milliseconds from the start of the 1-hour window (0 to 3599999).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ── Constants ──────────────────────────────────────────────────────────────────
GRID_MS: int = 1_000          # 1 second per bin
N_STEPS: int = 300            # 300 bins × 1s = 5 minutes
WINDOW_MS: int = 300_000      # 5 minutes in milliseconds
N_WINDOWS_PER_HOUR: int = 12  # 12 × 5min = 1 hour
MIN_TICKS_PER_WINDOW: int = 10


def load_binance_1h_file(path: Path | str) -> dict:
    """Load a single Binance 1h JSON file.

    Returns dict with keys: slug (str), ticks (list[dict]).
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict, got {type(data)} in {path}")
    ticks = data.get("ticks", [])
    if not isinstance(ticks, list):
        raise ValueError(f"Expected list for 'ticks' in {path}")
    slug = data.get("slug", path.stem)
    return {"slug": slug, "ticks": ticks}


def slice_1h_to_5m_windows(
    ticks: list[dict],
    hour_unix_ts: int,
) -> list[tuple[list[dict], int, int]]:
    """Slice 1h ticks into up to 12 five-minute windows.

    Args:
        ticks:        Raw trade ticks (t in ms from hour start, 0-3599999).
        hour_unix_ts: Unix timestamp (seconds) of the hour's start.

    Returns:
        List of (window_ticks, window_unix_ts, window_idx) tuples.
        - window_ticks: ticks with t remapped to local ms (0-299999).
        - window_unix_ts: Unix timestamp (seconds) of the window's start.
        - window_idx: 0-11.
        Windows with fewer than MIN_TICKS_PER_WINDOW ticks are skipped.
    """
    windows = []
    for k in range(N_WINDOWS_PER_HOUR):
        start_ms = k * WINDOW_MS
        end_ms   = start_ms + WINDOW_MS
        in_window = [t for t in ticks if start_ms <= t.get("t", 0) < end_ms]
        if len(in_window) < MIN_TICKS_PER_WINDOW:
            continue
        # Remap t to local window offset (0-based)
        local_ticks = [{**t, "t": t["t"] - start_ms} for t in in_window]
        window_unix_ts = hour_unix_ts + k * 300
        windows.append((local_ticks, window_unix_ts, k))
    return windows


def resample_5m_ticks_to_grid(
    ticks: list[dict],
    grid_ms: int = GRID_MS,
    n_steps: int = N_STEPS,
) -> pd.DataFrame:
    """Aggregate 5m window ticks into n_steps bins of grid_ms each.

    Returns DataFrame indexed 0..n_steps-1 with columns:
        vwap, open, close, high, low,
        vol_btc, vol_usd, buy_vol, sell_vol,
        tick_count, _has_data
    Forward-fills empty bins with previous values; backfills leading NaNs.
    """
    rows: list[dict] = []
    for step in range(n_steps):
        bin_start = step * grid_ms
        bin_end   = bin_start + grid_ms
        in_bin = [t for t in ticks if bin_start <= t.get("t", 0) < bin_end]

        if in_bin:
            prices  = np.array([float(t.get("price", 0.0)) for t in in_bin])
            volumes = np.array([float(t.get("volume", 0.0)) for t in in_bin])
            total_vol = float(volumes.sum())
            vwap = (float((prices * volumes).sum() / total_vol)
                    if total_vol > 0 else float(prices.mean()))
            buy_vol  = float(sum(t.get("volume", 0.0)
                                 for t in in_bin if not t.get("is_sell", False)))
            sell_vol = total_vol - buy_vol
            rows.append({
                "step":       step,
                "vwap":       vwap,
                "open":       float(prices[0]),
                "close":      float(prices[-1]),
                "high":       float(prices.max()),
                "low":        float(prices.min()),
                "vol_btc":    total_vol,
                "vol_usd":    float((prices * volumes).sum()),
                "buy_vol":    buy_vol,
                "sell_vol":   sell_vol,
                "tick_count": float(len(in_bin)),
                "_has_data":  True,
            })
        else:
            rows.append({
                "step":       step,
                "vwap":       np.nan,
                "open":       np.nan,
                "close":      np.nan,
                "high":       np.nan,
                "low":        np.nan,
                "vol_btc":    0.0,
                "vol_usd":    0.0,
                "buy_vol":    0.0,
                "sell_vol":   0.0,
                "tick_count": 0.0,
                "_has_data":  False,
            })

    df = pd.DataFrame(rows).set_index("step")
    for col in ("vwap", "open", "close", "high", "low"):
        df[col] = df[col].ffill().bfill().fillna(0.0)
    return df


def compute_5m_label(ticks: list[dict]) -> float:
    """Return 1.0 if BTC close > open for this 5m window, else 0.0.

    Uses first and last ticks by timestamp. Returns 0.5 if fewer than 2 ticks.
    """
    if len(ticks) < 2:
        return 0.5
    sorted_ticks = sorted(ticks, key=lambda t: t.get("t", 0))
    first_price = float(sorted_ticks[0].get("price", 0.0))
    last_price  = float(sorted_ticks[-1].get("price", 0.0))
    if first_price <= 0.0:
        return 0.5
    return 1.0 if last_price > first_price else 0.0
