"""
hourly/data_loader_1h.py — Binance 1h tick data loading and grid resampling.

Mirrors the pattern of data/preprocess.py:resample_binance_to_grid() but
scaled to 1-hour markets: 360 steps × 10-second bins = 3600s.

Data format (E:/btc_binance_1h_ticks/json_data/btc-updown-1h-{unix_ts}.json):
    {"slug": "btc-updown-1h-1577836800",
     "ticks": [{"t": 594, "price": 7195.24, "volume": 0.0015, "is_sell": True}, ...]}
    't' is milliseconds from the start of the 1-hour window (0 to 3599999).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ── Constants ──────────────────────────────────────────────────────────────────
GRID_MS: int = 10_000        # 10 seconds per bin
N_STEPS: int = 360           # 360 bins × 10s = 1 hour
MARKET_MS: int = 3_600_000   # 1 hour in milliseconds


def load_binance_1h_file(path: Path | str) -> dict:
    """Load a single Binance 1h JSON file.

    Returns dict with keys: slug (str), ticks (list[dict]).
    Raises ValueError if the file is invalid or empty.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict, got {type(data)} in {path}")
    ticks = data.get("ticks", [])
    if not isinstance(ticks, list):
        raise ValueError(f"Expected list for 'ticks' key in {path}")
    slug = data.get("slug", path.stem)
    return {"slug": slug, "ticks": ticks}


def resample_1h_ticks_to_grid(
    ticks: list[dict],
    grid_ms: int = GRID_MS,
    n_steps: int = N_STEPS,
) -> pd.DataFrame:
    """Aggregate Binance trade ticks into n_steps bins of grid_ms each.

    Returns DataFrame indexed 0..n_steps-1 with columns:
        vwap, open, close, high, low,
        vol_btc, vol_usd, buy_vol, sell_vol,
        tick_count, _has_data
    Forward-fills empty bins with previous values; backfills leading empties.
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
            vwap = float((prices * volumes).sum() / total_vol) if total_vol > 0 else float(prices.mean())
            buy_vol  = float(sum(t.get("volume", 0.0) for t in in_bin if not t.get("is_sell", False)))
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

    # Forward-fill price columns (carry last known price), then backfill leading NaN
    for col in ("vwap", "open", "close", "high", "low"):
        df[col] = df[col].ffill().bfill().fillna(0.0)

    return df


def compute_1h_label(ticks: list[dict]) -> float:
    """Return 1.0 if BTC close > open for this 1-hour window, else 0.0.

    Uses the first and last ticks by timestamp for open/close.
    Returns 0.5 (neutral) if there are fewer than 2 ticks.
    """
    if len(ticks) < 2:
        return 0.5
    sorted_ticks = sorted(ticks, key=lambda t: t.get("t", 0))
    first_price = float(sorted_ticks[0].get("price", 0.0))
    last_price  = float(sorted_ticks[-1].get("price", 0.0))
    if first_price <= 0.0:
        return 0.5
    return 1.0 if last_price > first_price else 0.0


def slug_to_unix_ts(slug: str) -> Optional[int]:
    """Extract unix timestamp from slug like 'btc-updown-1h-1577836800'.

    Returns None if the slug doesn't match the expected pattern.
    """
    m = re.search(r"-(\d{9,13})$", slug)
    if m:
        return int(m.group(1))
    return None


def get_all_1h_slugs(data_dir: Path | str) -> list[str]:
    """Return all available 1h Binance slug names, sorted by timestamp.

    Dynamically scans data_dir for .json files (handles ongoing downloads).
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    files = sorted(data_dir.glob("btc-updown-1h-*.json"))
    slugs = [f.stem for f in files]
    # Sort by embedded timestamp
    def _ts(slug: str) -> int:
        ts = slug_to_unix_ts(slug)
        return ts if ts is not None else 0
    return sorted(slugs, key=_ts)


def get_all_1h_paths(data_dir: Path | str) -> list[Path]:
    """Return all available 1h Binance file paths, sorted by timestamp."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    files = list(data_dir.glob("btc-updown-1h-*.json"))

    def _ts(p: Path) -> int:
        ts = slug_to_unix_ts(p.stem)
        return ts if ts is not None else 0

    return sorted(files, key=_ts)
