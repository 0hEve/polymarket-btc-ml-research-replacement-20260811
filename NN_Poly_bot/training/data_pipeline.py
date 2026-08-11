"""
training/data_pipeline.py — Dataset, feature-column, and record-building utilities.

Extracted from train.py (Phase 1 refactor).  All symbols are re-exported so
train.py can ``from NN_Poly_bot.training.data_pipeline import *`` with no
behavioural change.
"""
from __future__ import annotations

import hashlib
import json
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from NN_Poly_bot.config.env import Config


# ---------------------------------------------------------------------------
# Columns that must NEVER be model features (leakage / redundancy guards).
# ---------------------------------------------------------------------------
_PRICE_EXCLUDE = frozenset({
    "timestamp", "label", "resolution_yes", "market_slug",
    "future_ret", "future_price", "t",
    "p_yes", "p_no", "price", "implied_prob", "midpoint", "last_price",
    "best_bid_price", "best_ask_price", "mid_from_book",
    "yes_bids", "yes_asks",
    "trigger_side",
    "_start_ts_sec",
    "t_x", "t_y",
    "bid_depth_delta_5", "ask_depth_delta_5", "net_ob_flow_5",
    "price_accel", "spread_regime", "cum_flow_10",
    # Price-level features: direct market-consensus proxies (CLAUDE.md invariant 3).
    "price_level", "log_odds", "price_dist_mid",
    # Tri-modal time-grid raw columns excluded to prevent leakage.
    "poly_vwap", "poly_open", "poly_close",
    "btc_vwap",
    "poly_buy_count", "poly_tick_count",
    "btc_buy_volume", "btc_tick_count",
    "step",
})


def get_feature_columns(df: pd.DataFrame, exclude: frozenset | None = None) -> list[str]:
    """Return numeric columns not in the exclusion set."""
    _exc = _PRICE_EXCLUDE if exclude is None else exclude
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c not in _exc
    ]


# Keep old private name as alias.
_get_feature_columns = get_feature_columns


def feature_columns_hash(cols: list[str]) -> str:
    payload = json.dumps(list(cols), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_feature_columns_hash = feature_columns_hash


# ---------------------------------------------------------------------------
# LazyWindowDataset
# ---------------------------------------------------------------------------

class LazyWindowDataset(torch.utils.data.Dataset):
    """
    Memory-efficient dataset: stores per-market tick arrays and builds
    sliding windows on-the-fly in __getitem__.

    Avoids the ~25 GB peak that comes from pre-allocating all windows at once.
    Total RAM footprint is the size of the raw tick data (~300 MB for the full
    dataset) rather than (n_windows x seq_len x n_feat).

    Args:
        records : list of (feat_array, label[, confidence]) tuples where
                  feat_array has shape (n_ticks, n_feat) float32.
        seq_len : sliding window length (timesteps).
        stride  : step between consecutive windows (default 1).
    """

    def __init__(
        self,
        records: list[tuple[np.ndarray, float]],
        seq_len: int,
        stride: int = 1,
    ):
        self.seq_len = seq_len
        self.stride  = max(1, stride)
        self._feats  = [r[0] for r in records]
        self._labels = [float(r[1]) for r in records]
        self._conf   = [float(r[2]) if len(r) > 2 else 1.0 for r in records]
        window_counts = [
            max(0, (len(f) - seq_len) // self.stride + 1) for f in self._feats
        ]
        self._cumul = np.concatenate([[0], np.cumsum(window_counts)]).astype(np.int64)

    def __len__(self) -> int:
        return int(self._cumul[-1])

    def __getitem__(self, idx: int):
        m = int(np.searchsorted(self._cumul[1:], idx, side="right"))
        w = idx - int(self._cumul[m])
        start = w * self.stride
        x = self._feats[m][start : start + self.seq_len].copy()
        return torch.from_numpy(x), torch.tensor(self._labels[m], dtype=torch.float32)

    def all_labels(self) -> np.ndarray:
        parts = [
            np.full(int(self._cumul[i + 1] - self._cumul[i]), self._labels[i], dtype=np.float32)
            for i in range(len(self._labels))
        ]
        return np.concatenate(parts) if parts else np.array([], dtype=np.float32)

    def all_sample_weights(self, pos_class_w: float, neg_class_w: float) -> np.ndarray:
        parts = []
        for i in range(len(self._labels)):
            n_win = int(self._cumul[i + 1] - self._cumul[i])
            cw = pos_class_w if self._labels[i] == 1.0 else neg_class_w
            w = cw * max(self._conf[i], 1e-6)
            parts.append(np.full(n_win, w, dtype=np.float32))
        return np.concatenate(parts) if parts else np.array([], dtype=np.float32)


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def label_counts(records: list[tuple]) -> tuple[int, int]:
    yes = sum(1 for r in records if float(r[1]) >= 0.5)
    return yes, len(records) - yes


_label_counts = label_counts


def rebalance_records_by_label(
    records: list[tuple],
    *,
    seed: int = 42,
) -> list[tuple]:
    """Market-level label rebalance via oversampling the minority class."""
    yes_recs = [r for r in records if float(r[1]) >= 0.5]
    no_recs  = [r for r in records if float(r[1]) < 0.5]
    if not yes_recs or not no_recs:
        return list(records)
    rng = np.random.default_rng(seed)
    target = max(len(yes_recs), len(no_recs))

    def _upsample(src: list[tuple], n: int) -> list[tuple]:
        if len(src) >= n:
            return list(src[:n])
        idx = rng.integers(0, len(src), size=n - len(src))
        return list(src) + [src[int(i)] for i in idx]

    out = _upsample(yes_recs, target) + _upsample(no_recs, target)
    rng.shuffle(out)
    return out


_rebalance_records_by_label = rebalance_records_by_label


# ---------------------------------------------------------------------------
# Market-record builders
# ---------------------------------------------------------------------------

def build_market_records(
    df: pd.DataFrame,
    config: Config,
    seq_len: int,
    feature_columns: list[str] | None = None,
) -> tuple[list[tuple[str, float, int, np.ndarray]], list[str]]:
    """
    Memory-efficient replacement for the old _build_sliding_window_dataset.

    Returns (records, feature_columns) where each record is:
        (slug, label, market_idx, feat_array, confidence)
    feat_array has shape (n_early_ticks, n_feat) float32.
    """
    threshold = float(config.raw.get("data", {}).get("resolution_last_tick_threshold", 0.9))
    lower     = 1.0 - threshold
    max_frac  = float(config.raw.get("training", {}).get("max_train_tick_fraction", 0.60))

    price_col = next(
        (c for c in ("p_yes", "price", "implied_prob") if c in df.columns), None
    )
    if price_col is None:
        raise RuntimeError("No price column found.")

    sort_cols = ["market_slug", "timestamp"] if "timestamp" in df.columns else ["market_slug"]
    df_s = df.sort_values(sort_cols).reset_index(drop=True)

    if feature_columns is None:
        feature_columns = get_feature_columns(df_s)
    if not feature_columns:
        raise RuntimeError(
            "No usable feature columns. Ensure feature_engineering.py is "
            "computing derived features (returns, vol, ob_imbalance, etc.)."
        )

    df_s[feature_columns] = (
        df_s[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype(np.float32)
    )

    ob_only = bool(config.raw.get("training", {}).get("ob_only", False))
    _OB_CHECK_COLS = ["total_bid_depth", "total_ask_depth", "bid_size_1", "ob_imbalance"]

    records: list[tuple[str, float, int, np.ndarray]] = []
    skipped_short = skipped_ambiguous = skipped_no_ob = 0
    yes_windows = no_windows = 0

    for market_idx, (slug, group) in enumerate(df_s.groupby("market_slug", sort=False)):
        group = group.reset_index(drop=True)
        n_ticks = len(group)

        if ob_only:
            has_ob = any(
                c in group.columns and group[c].abs().max() > 0.0
                for c in _OB_CHECK_COLS
            )
            if not has_ob:
                skipped_no_ob += 1
                continue

        last_price = float(group[price_col].iloc[-1])
        if   last_price >= threshold: label = 1.0
        elif last_price <= lower:     label = 0.0
        else:
            skipped_ambiguous += 1
            continue

        max_end = max(seq_len, int(n_ticks * max_frac))
        n_early = min(max_end, n_ticks)

        if n_early < seq_len:
            skipped_short += 1
            continue

        feat = group.iloc[:n_early][feature_columns].to_numpy(dtype=np.float32)
        n_windows = n_early - seq_len + 1
        confidence = float((2.0 * abs(last_price - 0.5)) ** 2)
        records.append((slug, label, market_idx, feat, confidence))

        if label == 1.0:
            yes_windows += n_windows
        else:
            no_windows += n_windows

    total_windows = yes_windows + no_windows
    n_markets = df_s["market_slug"].nunique()
    n_used = len(records)
    print(
        f"[train] Market records: {n_used} used / {n_markets} total | "
        f"total_windows={total_windows:,} | "
        f"skipped_short={skipped_short} | skipped_ambiguous={skipped_ambiguous} | "
        f"skipped_no_ob={skipped_no_ob}{' (ob_only=True)' if ob_only else ''}"
    )
    if total_windows > 0:
        print(
            f"[train] Class balance: YES={yes_windows:,} ({100*yes_windows/total_windows:.1f}%) "
            f"NO={no_windows:,} ({100*no_windows/total_windows:.1f}%)"
        )

    return records, feature_columns


_build_market_records = build_market_records


def build_time_grid_records(
    config: Config,
    seq_len: int,
    stage_start_frac: float = 0.0,
    stage_end_frac: float = 0.30,
    label_mode: str = "resolution",
    horizon_steps: int | None = None,
    price_exclude: frozenset | None = None,
    stage_name: str = "early",
    include_binance_ob: bool = False,
    require_binance_ob: bool = False,
) -> tuple[list[tuple], list[str]]:
    """
    Builds training records using the tri-modal 5-second time-grid pipeline.

    Args:
        stage_start_frac:   Fraction of market steps to begin window selection.
        stage_end_frac:     Fraction of market steps to end window selection.
        label_mode:         "resolution" (final binary outcome) or "short_horizon".
        horizon_steps:      Steps ahead for short-horizon label.
        price_exclude:      Custom exclusion set. Defaults to _PRICE_EXCLUDE.
        stage_name:         Label for log output.
        include_binance_ob: Deprecated and ignored.
        require_binance_ob: Deprecated and ignored.

    Returns (records, feature_columns).
    """
    from NN_Poly_bot.data.loader import get_complete_market_slugs, load_market_summaries
    from NN_Poly_bot.data.loader import load_chainlink_prices
    from NN_Poly_bot.data.preprocess import build_time_grid_for_slug
    from NN_Poly_bot.features.feature_engineering import add_time_grid_features
    chainlink_prices = load_chainlink_prices(config)

    train_cfg = config.raw.get("training", {})
    data_cfg  = config.raw.get("data", {})
    n_steps   = 60
    grid_ms   = int(train_cfg.get("time_grid_seconds", 5)) * 1000

    if stage_start_frac == 0.0 and stage_end_frac == 0.30:
        stage_end_frac = float(train_cfg.get("max_train_time_frac", stage_end_frac))
    threshold = float(data_cfg.get("resolution_last_tick_threshold", 0.9))
    lower = 1.0 - threshold

    start_step = int(n_steps * stage_start_frac)
    end_step   = max(seq_len, int(n_steps * stage_end_frac))

    _exc = price_exclude if price_exclude is not None else _PRICE_EXCLUDE

    summaries = load_market_summaries(config)
    slug_to_winner: dict[str, float] = {}
    for s in summaries:
        if isinstance(s, dict) and "slug" in s and "winner" in s:
            w = str(s["winner"]).strip().lower()
            slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0

    slugs = get_complete_market_slugs(config)

    records: list[tuple] = []
    feat_cols: list[str] | None = None
    skipped_short = skipped_ambiguous = skipped_load = skipped_label = 0
    yes_windows = no_windows = 0

    for market_idx, slug in enumerate(slugs):
        cl_data = chainlink_prices.get(slug, {})
        ptb = cl_data.get("price_to_beat") if isinstance(cl_data, dict) else None
        try:
            grid_df = build_time_grid_for_slug(slug, config, grid_ms=grid_ms, price_to_beat=ptb)
        except Exception:
            skipped_load += 1
            continue

        if grid_df is None or len(grid_df) < seq_len:
            skipped_short += 1
            continue

        try:
            feat_df = add_time_grid_features(grid_df, slug=slug)
        except Exception:
            skipped_load += 1
            continue

        if label_mode == "resolution":
            if slug in slug_to_winner:
                label = slug_to_winner[slug]
            else:
                last_poly = feat_df.get("poly_close", feat_df.get("poly_vwap"))
                if last_poly is None:
                    skipped_label += 1
                    continue
                lp = float(last_poly.iloc[-1])
                if   lp >= threshold: label = 1.0
                elif lp <= lower:     label = 0.0
                else:
                    skipped_ambiguous += 1
                    continue
        else:
            skipped_label += 1
            continue

        numeric_cols = [
            c for c in feat_df.columns
            if pd.api.types.is_numeric_dtype(feat_df[c]) and c not in _exc
        ]
        if feat_cols is None:
            feat_cols = numeric_cols
        else:
            numeric_cols = [c for c in feat_cols if c in feat_df.columns]

        if not numeric_cols:
            skipped_load += 1
            continue

        sub = feat_df.iloc[start_step:end_step + 1][numeric_cols]
        if len(sub) < seq_len:
            skipped_short += 1
            continue

        feat = sub.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        n_win = len(sub) - seq_len + 1
        confidence = float((2.0 * abs(label - 0.5)) ** 2)
        records.append((slug, label, market_idx, feat, confidence))

        if label == 1.0:
            yes_windows += n_win
        else:
            no_windows += n_win

    if feat_cols is None:
        feat_cols = []

    total_windows = yes_windows + no_windows
    print(
        f"[train/{stage_name}] Time-grid records: {len(records)} used / {len(slugs)} slugs | "
        f"windows={total_windows:,} | "
        f"skip_short={skipped_short} skip_amb={skipped_ambiguous} "
        f"skip_load={skipped_load} skip_label={skipped_label}"
    )
    if total_windows > 0:
        print(
            f"[train/{stage_name}] Class balance: YES={yes_windows:,} "
            f"({100*yes_windows/total_windows:.1f}%) "
            f"NO={no_windows:,} ({100*no_windows/total_windows:.1f}%)"
        )

    return records, feat_cols


_build_time_grid_records = build_time_grid_records
