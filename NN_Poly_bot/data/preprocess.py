from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import Config, load_config
from NN_Poly_bot.data.loader import (
    align_ticks_and_books,
    attach_resolution_outcomes,
    load_full_ticks,
    load_order_books,
    load_binance_ticks_for_slug,
)
from NN_Poly_bot.features.feature_engineering import add_basic_features


def build_preprocessed_dataset(
    config: Config,
    allowed_slugs: set[str] | None = None,
) -> pd.DataFrame:
    """
    End-to-end historical preprocessing:
      - Load raw ticks (with market_slug) and order books.
      - Attach resolution_yes from market_summaries.json or last-tick heuristic.
      - Align via merge_asof on timestamp (left join so markets without OB data keep ticks).
      - Fill NaN OB columns with 0.0 for markets without order book data.
      - Compute baseline features.
      - Return a clean DataFrame ready for feature matrix construction / labeling.

    allowed_slugs: if provided, only tick files matching these slugs are loaded.
                   Passed from train_baseline when ob_only=True to halve RAM usage.
    """
    ticks = load_full_ticks(config, allowed_slugs=allowed_slugs)
    if ticks.empty:
        raise RuntimeError("No tick data available for preprocessing.")
    threshold = float(config.raw.get("data", {}).get("resolution_last_tick_threshold", 0.9))
    ticks = attach_resolution_outcomes(ticks, config, threshold_last_tick=threshold)
    books = load_order_books(config)
    merged = align_ticks_and_books(ticks, books, how="left")
    if merged.empty:
        raise RuntimeError("No merged historical data available for preprocessing.")

    # After tick-OB merge, the ticks' 't' column becomes 't_x' and OB's becomes 't_y'.
    # Restore 't' from 't_x' so add_basic_features can compute time_elapsed_frac /
    # time_remaining_frac during training (these are not computed otherwise).
    if "t" not in merged.columns and "t_x" in merged.columns:
        merged["t"] = merged["t_x"]

    # Fill NaN OB columns with 0.0 for markets that had no order book file.
    ob_cols = [
        "best_bid_price", "best_ask_price", "bid_size_1", "ask_size_1",
        "total_bid_depth", "total_ask_depth", "bid_depth_3", "ask_depth_3",
    ]
    for col in ob_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0.0)

    merged = add_basic_features(merged)
    return merged


def resample_poly_ticks_to_grid(
    ticks: list[dict],
    grid_ms: int = 5000,
    n_steps: int = 60,
) -> pd.DataFrame:
    """
    Aggregate Polymarket ticks into n_steps bins of grid_ms each.
    Returns DataFrame with columns: poly_vwap, poly_open, poly_close,
    poly_tick_count, poly_buy_count. Index 0..n_steps-1.
    Forward-fills empty bins (no trades → last known price).

    Live trading may inject synthetic midpoint observations with
    ``is_synthetic=True`` when websocket trade ticks are unavailable.
    Those observations should move the price path, but they should not inflate
    the real trade-count or buy-count features.
    """
    rows = []
    for step in range(n_steps):
        bin_start = step * grid_ms
        bin_end = bin_start + grid_ms
        in_bin = [t for t in ticks if bin_start <= t.get("t", 0) < bin_end]
        if in_bin:
            real_in_bin = [t for t in in_bin if not bool(t.get("is_synthetic", False))]
            prices = [float(t.get("p_yes", 0.5)) for t in in_bin]
            vwap = float(np.mean(prices))
            rows.append({
                "step": step,
                "poly_vwap": vwap,
                "poly_open": float(prices[0]),
                "poly_close": float(prices[-1]),
                "poly_tick_count": float(len(real_in_bin)),
                "poly_buy_count": float(
                    sum(
                        1
                        for t in real_in_bin
                        if str(t.get("trigger_side", "")).lower() == "yes"
                    )
                ),
                "_has_data": True,
            })
        else:
            rows.append({
                "step": step,
                "poly_vwap": np.nan,
                "poly_open": np.nan,
                "poly_close": np.nan,
                "poly_tick_count": 0.0,
                "poly_buy_count": 0.0,
                "_has_data": False,
            })

    df = pd.DataFrame(rows).set_index("step")
    # Forward-fill VWAP, open, close (last known price)
    for col in ("poly_vwap", "poly_open", "poly_close"):
        df[col] = df[col].ffill()
    # If still NaN at the start, backfill
    for col in ("poly_vwap", "poly_open", "poly_close"):
        df[col] = df[col].bfill().fillna(0.5)
    df.drop(columns=["_has_data"], inplace=True)
    return df


def resample_ob_to_grid(
    ob_records: list[dict],
    grid_ms: int = 5000,
    n_steps: int = 60,
) -> pd.DataFrame:
    """
    Forward-fill OB snapshots onto n_steps bins.
    Each bin gets the most recent OB snapshot with t < bin_end_ms.
    Returns: spread, rel_spread, ob_imbalance, depth_ratio, log_bid_depth,
             log_ask_depth, best_bid_price, best_ask_price.
    """
    if not ob_records:
        empty = pd.DataFrame({
            "best_bid_price": [np.nan] * n_steps,
            "best_ask_price": [np.nan] * n_steps,
            "spread": [0.0] * n_steps,
            "rel_spread": [0.0] * n_steps,
            "ob_imbalance": [0.0] * n_steps,
            "depth_ratio": [0.5] * n_steps,
            "log_bid_depth": [0.0] * n_steps,
            "log_ask_depth": [0.0] * n_steps,
        }, index=range(n_steps))
        empty.index.name = "step"
        return empty

    # Sort OB records by t
    ob_sorted = sorted(ob_records, key=lambda r: r.get("t", 0))
    ob_ts = [r.get("t", 0) for r in ob_sorted]

    rows = []
    last_ob = None
    for step in range(n_steps):
        bin_end = (step + 1) * grid_ms
        # Find the last OB snapshot before bin_end
        for r in reversed(ob_sorted):
            if r.get("t", 0) < bin_end:
                last_ob = r
                break

        if last_ob is None:
            rows.append({
                "step": step,
                "best_bid_price": np.nan,
                "best_ask_price": np.nan,
                "spread": 0.0,
                "rel_spread": 0.0,
                "ob_imbalance": 0.0,
                "depth_ratio": 0.5,
                "log_bid_depth": 0.0,
                "log_ask_depth": 0.0,
            })
            continue

        bb = float(last_ob.get("best_bid_price", 0.0) or 0.0)
        ba = float(last_ob.get("best_ask_price", 0.0) or 0.0)
        bs1 = float(last_ob.get("bid_size_1", 0.0) or 0.0)
        as1 = float(last_ob.get("ask_size_1", 0.0) or 0.0)
        tbd = float(last_ob.get("total_bid_depth", 0.0) or 0.0)
        tad = float(last_ob.get("total_ask_depth", 0.0) or 0.0)
        bd3 = float(last_ob.get("bid_depth_3", 0.0) or 0.0)

        spread = max(0.0, ba - bb) if ba > 0 and bb > 0 else 0.0
        mid = (ba + bb) / 2.0 if ba > 0 and bb > 0 else 0.5
        rel_spread = spread / mid if mid > 0 else 0.0
        denom_imb = (bs1 + as1)
        ob_imbalance = (bs1 - as1) / denom_imb if denom_imb > 0 else 0.0
        depth_total = tbd + tad
        depth_ratio = bd3 / (tad + 1e-8) if tad >= 0 else 0.5
        log_bid = float(np.log1p(tbd))
        log_ask = float(np.log1p(tad))

        rows.append({
            "step": step,
            "best_bid_price": bb,
            "best_ask_price": ba,
            "spread": spread,
            "rel_spread": rel_spread,
            "ob_imbalance": ob_imbalance,
            "depth_ratio": depth_ratio,
            "log_bid_depth": log_bid,
            "log_ask_depth": log_ask,
        })

    df = pd.DataFrame(rows).set_index("step")
    # Forward-fill then backfill NaN prices
    for col in ("best_bid_price", "best_ask_price"):
        df[col] = df[col].ffill().bfill().fillna(0.5)
    return df


def resample_binance_to_grid(
    ticks: list[dict],
    grid_ms: int = 5000,
    n_steps: int = 60,
    price_to_beat: float | None = None,
) -> pd.DataFrame:
    """
    Aggregate Binance trade ticks into n_steps bins.
    Returns: btc_vwap, btc_volume, btc_buy_volume, btc_tick_count, btc_delta.
    btc_delta = (vwap_t - vwap_0) / vwap_0 (% change from first non-empty bin).
    Forward-fills empty bins.
    """
    rows = []
    for step in range(n_steps):
        bin_start = step * grid_ms
        bin_end = bin_start + grid_ms
        in_bin = [t for t in ticks if bin_start <= t.get("t", 0) < bin_end]
        if in_bin:
            prices = np.array([float(t.get("price", 0.0)) for t in in_bin])
            volumes = np.array([float(t.get("volume", 0.0)) for t in in_bin])
            total_vol = float(volumes.sum())
            vwap = float((prices * volumes).sum() / total_vol) if total_vol > 0 else float(prices.mean())
            buy_vol = float(sum(t.get("volume", 0.0) for t in in_bin if not t.get("is_sell", False)))
            rows.append({
                "step": step,
                "btc_vwap": vwap,
                "btc_volume": total_vol,
                "btc_buy_volume": buy_vol,
                "btc_tick_count": float(len(in_bin)),
                "_has_data": True,
            })
        else:
            rows.append({
                "step": step,
                "btc_vwap": np.nan,
                "btc_volume": 0.0,
                "btc_buy_volume": 0.0,
                "btc_tick_count": 0.0,
                "_has_data": False,
            })

    df = pd.DataFrame(rows).set_index("step")
    df["btc_vwap"] = df["btc_vwap"].ffill().bfill().fillna(0.0)
    df.drop(columns=["_has_data"], inplace=True)

    # btc_delta = (vwap_t - baseline) / baseline
    # If price_to_beat (Chainlink oracle) is available, use it as baseline.
    # Otherwise fall back to Binance vwap at step 0 (old behavior).
    if price_to_beat is not None and price_to_beat > 0:
        baseline = price_to_beat
    else:
        baseline = float(df["btc_vwap"].iloc[0]) if not df.empty else 0.0

    if baseline > 0:
        df["btc_delta"] = (df["btc_vwap"] - baseline) / baseline
    else:
        df["btc_delta"] = 0.0

    return df


def _load_ob_records_for_slug(config: Config, slug: str) -> list[dict]:
    """Load OB records for a single slug, extracting per-snapshot features."""
    import json
    from json import JSONDecodeError
    ob_dir = config.order_books_dir
    path = ob_dir / f"{slug}_OB.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (JSONDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    records = []
    for rec in data.get("order_books", []):
        if not isinstance(rec, dict):
            continue
        # Extract L1+depth features from yes_bids/yes_asks
        yes_bids = rec.get("yes_bids") or []
        yes_asks = rec.get("yes_asks") or []
        bb = float(yes_bids[0][0]) if yes_bids else 0.0
        ba = float(yes_asks[0][0]) if yes_asks else 0.0
        bs1 = float(yes_bids[0][1]) if yes_bids else 0.0
        as1 = float(yes_asks[0][1]) if yes_asks else 0.0
        tbd = float(sum(float(l[1]) for l in yes_bids)) if yes_bids else 0.0
        tad = float(sum(float(l[1]) for l in yes_asks)) if yes_asks else 0.0
        bd3 = float(sum(float(l[1]) for l in yes_bids[:3])) if yes_bids else 0.0
        records.append({
            "t": float(rec.get("t", 0)),
            "best_bid_price": bb,
            "best_ask_price": ba,
            "bid_size_1": bs1,
            "ask_size_1": as1,
            "total_bid_depth": tbd,
            "total_ask_depth": tad,
            "bid_depth_3": bd3,
        })
    return records


def _load_poly_ticks_for_slug(config: Config, slug: str) -> list[dict]:
    """Load raw poly ticks for a single slug."""
    import json
    from json import JSONDecodeError
    poly_dir = config.full_ticks_dir
    path = poly_dir / f"{slug}_FULL.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (JSONDecodeError, OSError):
        return []
    if isinstance(data, dict):
        return data.get("ticks", [])
    return data if isinstance(data, list) else []


def build_time_grid_for_slug(
    slug: str,
    config: Config,
    grid_ms: int = 5000,
    n_steps: int = 60,
    include_binance_ob: bool = False,
    price_to_beat: float | None = None,
) -> Optional[pd.DataFrame]:
    """
    Loads all data sources for `slug`, resamples to a fixed time grid,
    and returns a merged DataFrame with n_steps rows and raw feature columns.
    Returns None if any required source is missing or too short.

    Columns include:
      poly_vwap, poly_open, poly_close, poly_tick_count, poly_buy_count
      best_bid_price, best_ask_price, spread, rel_spread, ob_imbalance,
      depth_ratio, log_bid_depth, log_ask_depth
      btc_vwap, btc_volume, btc_buy_volume, btc_tick_count, btc_delta
      time_elapsed_frac, time_remaining_frac, step
      (Binance OB features intentionally excluded)
    """
    poly_ticks = _load_poly_ticks_for_slug(config, slug)
    if not poly_ticks:
        return None

    ob_records = _load_ob_records_for_slug(config, slug)
    if not ob_records:
        return None

    btc_ticks = load_binance_ticks_for_slug(config, slug)
    if not btc_ticks:
        return None

    poly_grid = resample_poly_ticks_to_grid(poly_ticks, grid_ms=grid_ms, n_steps=n_steps)
    ob_grid = resample_ob_to_grid(ob_records, grid_ms=grid_ms, n_steps=n_steps)
    btc_grid = resample_binance_to_grid(btc_ticks, grid_ms=grid_ms, n_steps=n_steps,
                                         price_to_beat=price_to_beat)

    # Merge all three grids on step index
    grid = poly_grid.join(ob_grid, how="left").join(btc_grid, how="left")

    # Binance OB features are intentionally removed from the production contract.

    # PTB quality flag: 1.0 if real Chainlink Price-to-Beat was used, 0.0 if Binance fallback
    grid["has_ptb"] = 1.0 if price_to_beat is not None else 0.0

    # Time features
    grid["time_elapsed_frac"] = grid.index.astype(float) / n_steps
    grid["time_remaining_frac"] = 1.0 - grid["time_elapsed_frac"]

    # Reset index so step is a column (useful downstream)
    grid = grid.reset_index()  # step column

    # Fill any remaining NaN with 0
    grid = grid.fillna(0.0)

    return grid


def save_preprocessed_dataset(config: Config, df: pd.DataFrame) -> Path:
    artifacts_root = config.artifacts_root
    artifacts_root.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_root / "btc_5m_preprocessed.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def main() -> None:
    cfg = load_config()
    df = build_preprocessed_dataset(cfg)
    out_path = save_preprocessed_dataset(cfg, df)
    print(f"Preprocessed dataset saved to {out_path} with {len(df)} rows.")


if __name__ == "__main__":
    main()
