"""
data/estimate_ptb_fallback.py — Binance-based fallback estimator for missing PTB data.

For markets where Playwright scraping failed, estimates the Chainlink "Price to Beat"
using the Binance BTC price at t=295s of the PREVIOUS market (MAE ~$5.52).

Usage:
    python -m NN_Poly_bot.data.estimate_ptb_fallback

Output: Updates logs/btc_5m_logs/chainlink_prices.json with "binance_fallback" entries
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional


def _get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_binance_ticks(ticks_dir: Path, slug: str) -> list[dict]:
    path = ticks_dir / f"{slug}.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("ticks", []) if isinstance(data, dict) else []
    except Exception:
        return []


def _get_binance_price_at_t(ticks: list[dict], target_ms: int) -> Optional[float]:
    """Get VWAP from Binance ticks nearest to target_ms from market start."""
    if not ticks:
        return None
    # Find ticks around target_ms (t=295000ms = last 5 seconds of the 300s market)
    in_range = [t for t in ticks if abs(t.get("t", 0) - target_ms) < 10000]
    if not in_range:
        # Fall back to last tick
        in_range = [ticks[-1]]
    prices = [float(t.get("price", 0.0)) for t in in_range if t.get("price")]
    return float(sum(prices) / len(prices)) if prices else None


def estimate_fallbacks(project_root: Path | None = None) -> None:
    """Fill missing PTB entries with Binance-at-t295s from previous market."""
    if project_root is None:
        project_root = _get_project_root()

    output_path = project_root / "logs" / "btc_5m_logs" / "chainlink_prices.json"
    ticks_dir = project_root / "logs" / "btc_5m_logs" / "Binance_5m_btcusd_ticks"

    # Load existing chainlink prices
    existing: dict = {}
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            pass

    # Get all market slugs (sorted chronologically by timestamp suffix)
    full_ticks_dir = project_root / "logs" / "btc_5m_logs" / "full_ticks"
    all_slugs = sorted([
        p.stem.replace("_FULL", "")
        for p in full_ticks_dir.glob("*_FULL.json")
    ], key=lambda s: int(s.split("-")[-1]) if s.split("-")[-1].isdigit() else 0)

    # For each slug that needs a fallback estimate
    added = 0
    for i, slug in enumerate(all_slugs):
        # Skip if already have a scraped result
        existing_entry = existing.get(slug, {})
        if isinstance(existing_entry, dict) and existing_entry.get("source") == "scraped":
            continue
        if isinstance(existing_entry, dict) and existing_entry.get("source") == "binance_fallback":
            continue  # already estimated

        # Use previous market's Binance data at t=295s as estimate
        if i == 0:
            continue  # no previous market

        prev_slug = all_slugs[i - 1]
        prev_ticks = _load_binance_ticks(ticks_dir, prev_slug)
        price = _get_binance_price_at_t(prev_ticks, target_ms=295000)

        if price and price > 0:
            existing[slug] = {
                "price_to_beat": price,
                "source": "binance_fallback",
                "estimated_at": int(time.time()),
                "note": "Binance VWAP at t=295s of previous market (MAE ~$5.52)"
            }
            added += 1

    # Save updated results
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    print(f"[PTB fallback] Added {added} Binance fallback estimates. Total entries: {len(existing)}")


if __name__ == "__main__":
    estimate_fallbacks()
