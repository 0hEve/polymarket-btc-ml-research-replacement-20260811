"""
hourly/poly_1h_loader.py — Load and parse Polymarket 1h market data.

Converts human-readable Polymarket 1h slugs to unix timestamps and loads
the corresponding ticks, order books, and Binance feature grids.

Slug format examples:
    bitcoin-up-or-down-february-20-10am-et
    bitcoin-up-or-down-march-5-3pm-et
    bitcoin-up-or-down-january-15-12pm-et

Time zones: ET = Eastern Time (UTC-5 in winter, UTC-4 in summer).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np


# ── Month name map ──────────────────────────────────────────────────────────
_MONTH_MAP: dict[str, int] = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

# Pattern: bitcoin-up-or-down-{month}-{day}-{hour}{am/pm}-et
_SLUG_RE = re.compile(
    r"bitcoin-up-or-down-(\w+)-(\d{1,2})-(\d{1,2})(am|pm)-et"
)


def poly_1h_slug_to_unix_ts(slug: str, year: int = 2025) -> Optional[int]:
    """Parse a Polymarket 1h slug to a unix timestamp (UTC, start of hour).

    Args:
        slug: e.g. "bitcoin-up-or-down-february-20-10am-et"
        year: calendar year (default 2025; adjust if needed)

    Returns:
        Unix timestamp (int) in UTC, or None if parsing fails.
    """
    m = _SLUG_RE.search(slug)
    if not m:
        return None

    month_str = m.group(1).lower()
    day       = int(m.group(2))
    hour_12   = int(m.group(3))
    ampm      = m.group(4).lower()

    month = _MONTH_MAP.get(month_str)
    if month is None:
        return None

    # Convert 12-hour to 24-hour
    if ampm == "am":
        hour_24 = 0 if hour_12 == 12 else hour_12
    else:
        hour_24 = hour_12 if hour_12 == 12 else hour_12 + 12

    # ET offset: assume EST (UTC-5) for winter, EDT (UTC-4) for summer.
    # Rough DST: second Sunday in March to first Sunday in November.
    # For simplicity, use a conservative heuristic.
    dt_naive = datetime(year, month, day, hour_24, 0, 0)
    is_dst   = _is_eastern_dst(dt_naive)
    et_offset = timedelta(hours=-4 if is_dst else -5)
    dt_utc   = dt_naive - et_offset  # Convert ET -> UTC
    unix_ts  = int(dt_utc.replace(tzinfo=timezone.utc).timestamp())
    return unix_ts


def _is_eastern_dst(dt: datetime) -> bool:
    """True if the given datetime (naive, assumed ET) is in Eastern Daylight Time."""
    # DST begins second Sunday in March, ends first Sunday in November.
    # Simple heuristic: April–October is DST.
    return 4 <= dt.month <= 10


def load_poly_1h_ticks(full_ticks_dir: Path, slug: str) -> list[dict]:
    """Load Polymarket 1h tick file for a slug.

    Returns list of tick dicts with 't', 'p_yes', 'p_no', 'trigger_side'.
    't' is milliseconds from market start (may be negative for pre-market).
    """
    fname = full_ticks_dir / f"{slug}_FULL.json"
    if not fname.exists():
        return []
    try:
        with fname.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data.get("ticks", [])
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def load_poly_1h_ob(order_books_dir: Path, slug: str) -> list[dict]:
    """Load Polymarket 1h order book records for a slug.

    Returns list of OB snapshot dicts.
    """
    fname = order_books_dir / f"{slug}_OB.json"
    if not fname.exists():
        return []
    try:
        with fname.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data.get("order_books", [])
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def load_market_summaries_1h(logs_dir: Path) -> dict[str, dict]:
    """Load market_summaries.json for 1h markets.

    Returns dict mapping slug -> summary dict.
    """
    path = logs_dir / "market_summaries.json"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {d["slug"]: d for d in data if isinstance(d, dict) and "slug" in d}
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def get_all_poly_1h_slugs(full_ticks_dir: Path) -> list[str]:
    """Return all available Polymarket 1h market slugs (sorted by filename)."""
    if not full_ticks_dir.exists():
        return []
    files = sorted(full_ticks_dir.glob("bitcoin-up-or-down-*_FULL.json"))
    return [f.stem.replace("_FULL", "") for f in files]


def find_binance_file_for_slug(
    slug: str,
    binance_data_dir: Path,
    year: int = 2025,
    tolerance_s: int = 3600,
) -> Optional[Path]:
    """Find the Binance 1h file matching a Polymarket slug.

    Parses the slug's timestamp and searches for a Binance file with
    the closest matching unix timestamp (within tolerance_s seconds).

    Args:
        slug:             Polymarket 1h slug.
        binance_data_dir: Directory with btc-updown-1h-*.json files.
        year:             Year to use for slug parsing.
        tolerance_s:      Max seconds difference to accept as a match.

    Returns:
        Path to matching Binance file, or None if not found.
    """
    from NN_Poly_bot.hourly.data_loader_1h import get_all_1h_paths, slug_to_unix_ts

    target_ts = poly_1h_slug_to_unix_ts(slug, year=year)
    if target_ts is None:
        return None

    all_paths = get_all_1h_paths(binance_data_dir)
    best_path: Optional[Path] = None
    best_diff = float("inf")

    for p in all_paths:
        ts = slug_to_unix_ts(p.stem)
        if ts is None:
            continue
        diff = abs(ts - target_ts)
        if diff < best_diff and diff <= tolerance_s:
            best_diff = diff
            best_path = p

    return best_path
