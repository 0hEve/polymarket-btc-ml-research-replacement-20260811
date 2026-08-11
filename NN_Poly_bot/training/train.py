from __future__ import annotations

import joblib
import shutil
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import json
import hashlib

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F

from NN_Poly_bot.config.env import Config
from NN_Poly_bot.data.preprocess import (
    build_preprocessed_dataset, save_preprocessed_dataset,
    build_time_grid_for_slug,
)
from NN_Poly_bot.features.feature_engineering import build_feature_matrix, add_time_grid_features
from NN_Poly_bot.data.dataset import HistoricalDataset
from NN_Poly_bot.models.sequence_model import SequenceModel
from NN_Poly_bot.models.model_registry import build_model
from NN_Poly_bot.training.checkpoints import save_checkpoint
from NN_Poly_bot.core.symmetry import resolve_symmetric_trading_params
from NN_Poly_bot.training.loss import composite_loss as _composite_loss
from NN_Poly_bot.utils.seed import set_global_seed


@dataclass
class TrainResult:
    model_path: Path
    input_dim: int
    seq_len: int


def _feature_columns_hash(cols: list[str]) -> str:
    payload = json.dumps(list(cols), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Columns that must NEVER be model features.
#
# price_level, price_dist_mid, log_odds are EXCLUDED â€” they are direct
# market-consensus proxies with no edge value.  At tick 60%, naive
# price-threshold accuracy = 76%.  CLAUDE.md invariant 3.
# ---------------------------------------------------------------------------
_PRICE_EXCLUDE = frozenset({
    "timestamp", "label", "resolution_yes", "market_slug",
    "future_ret", "future_price", "t",
    "p_yes", "p_no", "price", "implied_prob", "midpoint", "last_price",
    "best_bid_price", "best_ask_price", "mid_from_book",
    # Raw OB list columns (not numeric, but guard anyway)
    "yes_bids", "yes_asks",
    # Raw trigger string
    "trigger_side",
    # Internal loader helper
    "_start_ts_sec",
    # Merge artifacts â€” raw t offsets (redundant with time_elapsed_frac, non-normalised)
    "t_x", "t_y",
    # OB-delta features: excluded â€” collinear with the new OFI features.
    "bid_depth_delta_5", "ask_depth_delta_5", "net_ob_flow_5",
    "price_accel", "spread_regime", "cum_flow_10",
    # Price-level features: MUST NOT be model inputs (CLAUDE.md invariant 3).
    "price_level", "log_odds", "price_dist_mid",
    # --- Tri-modal time-grid raw price/count columns (excluded to prevent leakage) ---
    # Raw Poly price: same leak as price_level (reveals YES consensus directly).
    "poly_vwap", "poly_open", "poly_close",
    # Raw BTC VWAP: absolute price level; normalized btc_delta/btc_return_* are used instead.
    "btc_vwap",
    # Raw counts before normalization: use poly_buy_ratio_*/poly_tick_intensity instead.
    "poly_buy_count", "poly_tick_count",
    # Raw Binance counts: use btc_buy_ratio/btc_tick_intensity instead.
    "btc_buy_volume", "btc_tick_count",
    # Time-grid step index (redundant with time_elapsed_frac).
    "step",
})


def _get_feature_columns(df: pd.DataFrame, exclude: frozenset | None = None) -> list[str]:
    _exc = _PRICE_EXCLUDE if exclude is None else exclude
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c not in _exc
    ]


def _simulate_val_trading(
    model: torch.nn.Module,
    val_records: list[tuple[np.ndarray, float]],
    seq_len: int,
    device: torch.device,
    edge_threshold: float = 0.15,
    long_edge_threshold: float | None = None,
    short_edge_threshold: float | None = None,
) -> dict:
    """Simulate simplified trading on validation markets to compute hit rate + PF.

    Direction-aware thresholds: optional long/short thresholds with fallback
    to edge_threshold when not provided.
    For each val market, iterate over ALL valid windows (end_idx from seq_len-1
    to len(feat_arr)-1) and take the FIRST signal that exceeds the edge threshold.
    This mirrors the backtester's multi-step evaluation and reduces variance vs
    last-window-only evaluation.
    LONG when pred > 0.5 + edge, SHORT when pred < 0.5 - edge.

    Returns dict with val_hit_rate, val_pf, val_n_trades, val_n_long, val_n_short.
    """
    model.eval()
    wins, losses = 0, 0
    n_long, n_short = 0, 0
    long_edge = edge_threshold if long_edge_threshold is None else float(long_edge_threshold)
    short_edge = edge_threshold if short_edge_threshold is None else float(short_edge_threshold)
    with torch.no_grad():
        for feat_arr, label, *_ in val_records:
            if len(feat_arr) < seq_len:
                continue
            # Batch all windows for this market into a single forward pass
            n_windows = len(feat_arr) - seq_len + 1
            windows = np.stack([feat_arr[i:i + seq_len] for i in range(n_windows)])
            batch = torch.from_numpy(windows).to(device)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _out = model(batch)
            else:
                _out = model(batch)
            _logit_t = (_out[0] if isinstance(_out, tuple) else _out).float().squeeze(-1)
            preds = torch.sigmoid(_logit_t).cpu().numpy()

            # Sequential scan for first signal (same logic, vectorized predictions)
            for pred in preds:
                if pred > 0.5 + long_edge:
                    n_long += 1
                    if label == 1.0:
                        wins += 1
                    else:
                        losses += 1
                    break
                elif pred < 0.5 - short_edge:
                    n_short += 1
                    if label == 0.0:
                        wins += 1
                    else:
                        losses += 1
                    break

    n_trades = wins + losses
    hit_rate = wins / n_trades if n_trades > 0 else 0.0
    pf = wins / max(losses, 1)  # simplified PF (equal-sized bets)
    return {
        "val_hit_rate": hit_rate, "val_pf": pf, "val_n_trades": n_trades,
        "val_n_long": n_long, "val_n_short": n_short,
    }


def _true_val_composite(
    *,
    profit_factor: float,
    sharpe: float,
    total_return: float,
    n_trades: int,
    max_drawdown: float,
    min_trades: int = 60,
    max_drawdown_limit: float = 0.20,
) -> float:
    """
    Backtest-grounded selection score:
      0.5 * PF + 0.3 * Sharpe + 0.2 * (10 * total_return)

    Gating constraints:
      - n_trades >= min_trades
      - max_drawdown >= -max_drawdown_limit
    """
    if n_trades < min_trades:
        return float("-inf")
    if max_drawdown < -abs(max_drawdown_limit):
        return float("-inf")
    return (
        0.5 * float(profit_factor)
        + 0.3 * float(sharpe)
        + 0.2 * float(total_return) * 10.0
    )


def _run_true_val_backtest(
    *,
    config: Config,
    model: torch.nn.Module,
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    use_attention: bool,
    use_dual_output: bool,
    arch_type: str = "lstm",
    val_slugs: list[str],
    temp_name: str = "_tmp_val_model.pt",
) -> dict:
    """
    Run the full backtester on validation slugs using current in-memory model weights.
    Uses identical production execution logic (fees/filters/sizing).
    """
    if not val_slugs:
        return {
            "final_bankroll": 0.0,
            "total_return": 0.0,
            "n_trades": 0,
            "hit_rate": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "profit_factor": 0.0,
        }

    tmp_path = config.artifacts_root / temp_name
    save_checkpoint(
        tmp_path, model, input_dim,
        hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
        use_attention=use_attention, use_dual_output=use_dual_output,
        arch_type=arch_type,
    )
    try:
        from NN_Poly_bot.backtesting.backtester import run_backtest

        bt = run_backtest(
            config,
            allowed_slugs=val_slugs,
            model_path_override=tmp_path,
            temperature_override=1.0,  # during training, evaluate raw logits consistently
            quiet=True,
        )
        s = bt.summary
        return {
            "final_bankroll": float(s.final_bankroll),
            "total_return": float(s.total_return),
            "n_trades": int(s.n_trades),
            "hit_rate": float(s.hit_rate),
            "max_drawdown": float(s.max_drawdown),
            "sharpe": float(s.sharpe),
            "profit_factor": float(s.profit_factor),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Temperature scaling (post-training calibration)
# ---------------------------------------------------------------------------

def _fit_temperature_scaling(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Fit temperature parameter T by minimizing NLL on validation logits.
    Returns the fitted T value (T > 1 means model is overconfident).
    """
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for xb, yb, *_ in val_loader:
            xb = xb.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logit = model(xb)
            else:
                logit = model(xb)
            all_logits.append(logit.detach().float().cpu().view(-1))
            all_labels.append(yb.view(-1))
    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    # Optimize T using LBFGS (fast convergence for 1D problem)
    temperature = torch.nn.Parameter(torch.ones(1))
    opt_t = torch.optim.LBFGS([temperature], lr=0.01, max_iter=100)
    bce = nn.BCEWithLogitsLoss()

    def eval_closure():
        opt_t.zero_grad()
        scaled_logits = all_logits / temperature.clamp(min=1.0, max=10.0)
        loss = bce(scaled_logits, all_labels)
        loss.backward()
        return loss

    opt_t.step(eval_closure)
    T = float(temperature.item())
    T = max(1.0, min(10.0, T))
    print(f"[train] Temperature scaling: T={T:.4f} (>1=overconfident; floor=1.0)")
    return T


def _fit_temperature_scaling_from_tensors(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
) -> float:
    """
    Fit temperature parameter T from pre-computed logits and labels.
    Floor raised to 1.0: T < 1.0 (sharpening) causes Kelly to max-size on every trade.
    """
    # Optimize T using LBFGS (fast convergence for 1D problem)
    temperature = torch.nn.Parameter(torch.ones(1))
    opt_t = torch.optim.LBFGS([temperature], lr=0.01, max_iter=100)
    bce = nn.BCEWithLogitsLoss()

    def eval_closure():
        opt_t.zero_grad()
        scaled_logits = all_logits / temperature.clamp(min=1.0, max=10.0)
        loss = bce(scaled_logits, all_labels)
        loss.backward()
        return loss

    opt_t.step(eval_closure)
    T = float(temperature.item())
    T = max(1.0, min(10.0, T))
    return T


# ---------------------------------------------------------------------------
# LazyWindowDataset
# ---------------------------------------------------------------------------

class LazyWindowDataset(torch.utils.data.Dataset):
    """
    Memory-efficient dataset: stores per-market tick arrays and builds
    sliding windows on-the-fly in __getitem__.

    Avoids the ~25 GB peak that comes from pre-allocating all windows at
    once.  Total RAM footprint is the size of the raw tick data (~300 MB
    for the full dataset) rather than (n_windows x seq_len x n_feat).

    Args:
        records : list of (feat_array, label) where feat_array has shape
                  (n_ticks, n_feat) float32 and label is 0.0 or 1.0.
        seq_len : sliding window length (timesteps).
    """

    def __init__(self, records: list[tuple[np.ndarray, float]], seq_len: int,
                 stride: int = 1):
        self.seq_len = seq_len
        self.stride  = max(1, stride)
        self._feats  = [r[0] for r in records]
        self._labels = [float(r[1]) for r in records]
        # r[2] = resolution confidence (optional; defaults to 1.0 for backward compat)
        self._conf   = [float(r[2]) if len(r) > 2 else 1.0 for r in records]
        # r[3] = entry price (last poly_vwap); used by payoff-aware loss
        self._prices = [float(r[3]) if len(r) > 3 else 0.5 for r in records]
        window_counts = [
            max(0, (len(f) - seq_len) // self.stride + 1) for f in self._feats
        ]
        self._cumul   = np.concatenate([[0], np.cumsum(window_counts)]).astype(np.int64)

    def __len__(self) -> int:
        return int(self._cumul[-1])

    def __getitem__(self, idx: int):
        # Locate which market this window belongs to via binary search
        m = int(np.searchsorted(self._cumul[1:], idx, side="right"))
        w = idx - int(self._cumul[m])
        start = w * self.stride
        x = self._feats[m][start : start + self.seq_len].copy()
        return (
            torch.from_numpy(x),
            torch.tensor(self._labels[m], dtype=torch.float32),
            torch.tensor(self._prices[m], dtype=torch.float32),
        )

    def all_labels(self) -> np.ndarray:
        """Return label for every window (used for WeightedRandomSampler)."""
        parts = [
            np.full(int(self._cumul[i + 1] - self._cumul[i]), self._labels[i], dtype=np.float32)
            for i in range(len(self._labels))
        ]
        return np.concatenate(parts) if parts else np.array([], dtype=np.float32)

    def all_sample_weights(self, pos_class_w: float, neg_class_w: float) -> np.ndarray:
        """Per-window weight = class_balance_weight x resolution_confidence."""
        parts = []
        for i in range(len(self._labels)):
            n_win = int(self._cumul[i + 1] - self._cumul[i])
            cw = pos_class_w if self._labels[i] == 1.0 else neg_class_w
            w = cw * max(self._conf[i], 1e-6)
            parts.append(np.full(n_win, w, dtype=np.float32))
        return np.concatenate(parts) if parts else np.array([], dtype=np.float32)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _make_dataloaders(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    train_frac: float,
    val_frac: float,
    seq_len: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    n_total = len(dataset)
    if n_total <= 0:
        raise RuntimeError("No samples available to create DataLoaders.")
    n_train = int(n_total * train_frac)
    n_val   = int(n_total * val_frac)
    kw = dict(shuffle=False, pin_memory=True, num_workers=0)
    return (
        DataLoader(torch.utils.data.Subset(dataset, range(0, n_train)),             batch_size=batch_size, **kw),
        DataLoader(torch.utils.data.Subset(dataset, range(n_train, n_train+n_val)), batch_size=batch_size, **kw),
        DataLoader(torch.utils.data.Subset(dataset, range(n_train+n_val, n_total)), batch_size=batch_size, **kw),
    )


def _build_market_records(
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
        feature_columns = _get_feature_columns(df_s)
    if not feature_columns:
        raise RuntimeError(
            "No usable feature columns. Ensure feature_engineering.py is "
            "computing derived features (returns, vol, ob_imbalance, etc.)."
        )

    # Clean NaN/Inf BEFORE extracting features â€” must match backtester cleaning.
    df_s[feature_columns] = (
        df_s[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype(np.float32)
    )

    ob_only = bool(config.raw.get("training", {}).get("ob_only", False))
    _OB_CHECK_COLS = ["total_bid_depth", "total_ask_depth", "bid_size_1", "ob_imbalance"]

    records: list[tuple[str, float, int, np.ndarray]] = []
    skipped_short, skipped_ambiguous, skipped_no_ob = 0, 0, 0
    yes_windows, no_windows = 0, 0

    for market_idx, (slug, group) in enumerate(df_s.groupby("market_slug", sort=False)):
        group = group.reset_index(drop=True)
        n_ticks = len(group)

        if ob_only:
            has_ob = False
            for ob_col in _OB_CHECK_COLS:
                if ob_col in group.columns and group[ob_col].abs().max() > 0.0:
                    has_ob = True
                    break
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


def _label_counts(records: list[tuple]) -> tuple[int, int]:
    yes = sum(1 for r in records if float(r[1]) >= 0.5)
    no = len(records) - yes
    return yes, no


def _rebalance_records_by_label(
    records: list[tuple],
    *,
    seed: int = 42,
) -> list[tuple]:
    """
    Market-level label rebalance for structural symmetry.

    Oversamples the minority class to match the majority class, then shuffles.
    """
    yes_recs = [r for r in records if float(r[1]) >= 0.5]
    no_recs = [r for r in records if float(r[1]) < 0.5]
    if not yes_recs or not no_recs:
        return list(records)

    rng = np.random.default_rng(seed)
    target = max(len(yes_recs), len(no_recs))

    def _upsample(src: list[tuple], n_target: int) -> list[tuple]:
        if len(src) >= n_target:
            return list(src[:n_target])
        extra_idx = rng.integers(low=0, high=len(src), size=n_target - len(src))
        return list(src) + [src[int(i)] for i in extra_idx]

    out = _upsample(yes_recs, target) + _upsample(no_recs, target)
    rng.shuffle(out)
    return out


def _build_time_grid_records(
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
    from NN_Poly_bot.data.loader import get_complete_market_slugs, load_market_summaries, load_chainlink_prices

    train_cfg = config.raw.get("training", {})
    data_cfg = config.raw.get("data", {})
    n_steps = 60
    grid_ms = int(train_cfg.get("time_grid_seconds", 5)) * 1000
    # For backward compat: if stage_end_frac matches default and max_train_time_frac exists, use it
    if stage_start_frac == 0.0 and stage_end_frac == 0.30:
        stage_end_frac = float(train_cfg.get("max_train_time_frac", stage_end_frac))
    threshold = float(data_cfg.get("resolution_last_tick_threshold", 0.9))
    lower = 1.0 - threshold

    start_step = int(n_steps * stage_start_frac)
    end_step   = max(seq_len, int(n_steps * stage_end_frac))  # inclusive upper bound for windows

    _exc = price_exclude if price_exclude is not None else _PRICE_EXCLUDE

    # Load resolution map from market_summaries.json once
    summaries = load_market_summaries(config)
    slug_to_winner: dict[str, float] = {}
    for s in summaries:
        if isinstance(s, dict) and "slug" in s and "winner" in s:
            w = str(s["winner"]).strip().lower()
            slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0

    slugs = get_complete_market_slugs(config)
    print(f"[train:{stage_name}] Time-grid: {len(slugs)} complete markets | "
          f"steps [{start_step}..{end_step}] | label={label_mode} horizon={horizon_steps} "
          f"| contract=poly+ob+btc")

    # Load Chainlink PTB data once for all slugs
    chainlink_prices = load_chainlink_prices(config)
    _ptb_count = sum(1 for v in chainlink_prices.values() if isinstance(v, dict) and v.get("price_to_beat"))
    print(f"[train:{stage_name}] Chainlink PTB: {_ptb_count}/{len(chainlink_prices)} slugs have PTB data")

    feature_columns: list[str] | None = None
    records: list[tuple] = []
    skipped_short, skipped_no_label, skipped_ambiguous, failed, skipped_horizon = 0, 0, 0, 0, 0
    yes_count, no_count = 0, 0

    for market_idx, slug in enumerate(slugs):
        # Load + resample to time grid
        _cl_data = chainlink_prices.get(slug, {})
        _ptb = _cl_data.get("price_to_beat") if isinstance(_cl_data, dict) else None
        grid = build_time_grid_for_slug(
            slug, config, grid_ms=grid_ms, n_steps=n_steps,
            include_binance_ob=False, price_to_beat=_ptb,
        )
        if grid is None:
            failed += 1
            continue

        # Add rolling/derived features
        grid = add_time_grid_features(grid, slug=slug)

        # Determine feature columns (from first successful market)
        if feature_columns is None:
            feature_columns = _get_feature_columns(grid, exclude=_exc)
            if not feature_columns:
                raise RuntimeError(f"No usable time-grid feature columns for stage={stage_name}.")

        # Ensure all feature columns exist
        for col in feature_columns:
            if col not in grid.columns:
                grid[col] = 0.0

        # Clean NaN/Inf
        grid[feature_columns] = (
            grid[feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float32)
        )

        # Select rows in the stage window [start_step..end_step]
        stage_grid = grid.iloc[start_step : end_step]
        if len(stage_grid) < seq_len:
            skipped_short += 1
            continue

        # Determine label
        if label_mode == "resolution":
            if slug in slug_to_winner:
                label = slug_to_winner[slug]
            else:
                last_vwap = float(grid["poly_vwap"].iloc[-1]) if "poly_vwap" in grid.columns else 0.5
                if last_vwap >= threshold:
                    label = 1.0
                elif last_vwap <= lower:
                    label = 0.0
                else:
                    skipped_ambiguous += 1
                    continue
        elif label_mode == "short_horizon":
            # Short-horizon label: did poly_vwap rise in the next horizon_steps steps?
            # Use the LAST step of the stage window as the reference point.
            if "poly_vwap" not in grid.columns or horizon_steps is None:
                skipped_no_label += 1
                continue
            t = end_step - 1  # last step of stage window (0-indexed into full grid)
            t_future = t + horizon_steps
            if t_future >= len(grid):
                skipped_horizon += 1
                continue
            vwap_now    = float(grid["poly_vwap"].iloc[t])
            vwap_future = float(grid["poly_vwap"].iloc[t_future])
            label = 1.0 if vwap_future > vwap_now else 0.0
        else:
            raise ValueError(f"Unknown label_mode: {label_mode!r}")

        feat = stage_grid[feature_columns].to_numpy(dtype=np.float32)
        last_vwap_for_conf = float(grid["poly_vwap"].iloc[-1]) if "poly_vwap" in grid.columns else 0.5
        confidence = float((2.0 * abs(last_vwap_for_conf - 0.5)) ** 2)

        records.append((slug, label, market_idx, feat, confidence, last_vwap_for_conf))
        if label == 1.0:
            yes_count += 1
        else:
            no_count += 1

        if (market_idx + 1) % 100 == 0:
            print(f"[train:{stage_name}] {market_idx+1}/{len(slugs)} slugs "
                  f"({len(records)} usable)", flush=True)

    total = yes_count + no_count
    print(
        f"[train:{stage_name}] Records: {len(records)} / {len(slugs)} | "
        f"YES={yes_count} NO={no_count} | "
        f"skipped_short={skipped_short} ambiguous={skipped_ambiguous} "
        f"failed={failed} no_horizon={skipped_horizon}"
    )
    if total > 0:
        print(f"[train:{stage_name}] Class balance: YES={100*yes_count/total:.1f}% NO={100*no_count/total:.1f}%")

    return records, feature_columns or []


def _build_labels_from_future_returns(df, price_col="price", horizon_steps=1,
                                       horizon_seconds=None, horizon_tolerance_seconds=60):
    if price_col not in df.columns:
        for alt in ("last_price", "implied_prob", "midpoint", "p_yes"):
            if alt in df.columns: price_col = alt; break
    df = df.copy()
    prices = df[price_col].astype(float)
    if horizon_seconds is not None and "timestamp" in df.columns:
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["target_ts"] = df["timestamp"] + pd.to_timedelta(horizon_seconds, unit="s")
        right = df[["timestamp", price_col]].rename(columns={price_col: "future_price"})
        df = pd.merge_asof(df.sort_values("target_ts"), right.sort_values("timestamp"),
                           left_on="target_ts", right_on="timestamp", direction="backward",
                           tolerance=pd.to_timedelta(horizon_tolerance_seconds, unit="s"))
        future = df["future_price"].astype(float)
    else:
        future = prices.shift(-horizon_steps)
    df["label"] = (future - prices) * 100.0
    return df.dropna().reset_index(drop=True)


def _load_or_build_training_data(
    config: Config, seq_len: int = 60
) -> Tuple[np.ndarray, np.ndarray, int, list[str], np.ndarray | None]:
    """Returns (X, y, input_dim, feature_columns, market_ids).

    Used only for legacy regression mode.
    """
    parquet_path   = config.artifacts_root / "btc_5m_preprocessed.parquet"
    train_cfg      = config.raw["training"]

    if parquet_path.exists():
        merged = pd.read_parquet(parquet_path)
        if "market_slug" not in merged.columns:
            print("[train] Rebuilding parquet (missing market_slug).")
            merged = build_preprocessed_dataset(config)
            save_preprocessed_dataset(config, merged)
    else:
        merged = build_preprocessed_dataset(config)

    config.artifacts_root.mkdir(parents=True, exist_ok=True)

    horizon_seconds = train_cfg.get("label_horizon_seconds")
    merged = _build_labels_from_future_returns(
        merged, horizon_steps=1,
        horizon_seconds=int(horizon_seconds) if horizon_seconds else None,
        horizon_tolerance_seconds=int(train_cfg.get("label_horizon_tolerance_seconds", 60)),
    )
    clip_abs = train_cfg.get("target_clip_abs")
    if clip_abs:
        merged["label"] = merged["label"].clip(-clip_abs, clip_abs)
    if "market_slug" in merged.columns and "timestamp" in merged.columns:
        merged = merged.sort_values(["market_slug", "timestamp"]).reset_index(drop=True)
    feat_cols = _get_feature_columns(merged)
    (config.artifacts_root / "feature_columns.json").write_text(
        pd.Series(feat_cols).to_json(orient="values"), encoding="utf-8"
    )
    (config.artifacts_root / "target_type.json").write_text(
        json.dumps({"target": "regression"}), encoding="utf-8"
    )
    X_raw, y_raw = build_feature_matrix(merged, feature_columns=feat_cols, label_column="label")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    joblib.dump(scaler, config.artifacts_root / "feature_scaler.pkl")
    print(f"Saved feature scaler to {config.artifacts_root / 'feature_scaler.pkl'}")
    return X_scaled, y_raw, X_scaled.shape[1], feat_cols, None


def _run_pretrain_stage(config: Config) -> Path:
    """
    Stage 1 of transfer learning: train on all ~2500 markets WITHOUT Binance OB features.

    Binance OB features (binance_ob_*) are completely excluded from the feature set.
    The model learns general Polymarket microstructure from poly ticks, poly OB, and
    Binance trade ticks only.

    Saves:
      artifacts/checkpoint_pretrain.pt       â€” pretrain checkpoint
      artifacts/feature_scaler_pretrain.pkl  â€” pretrain scaler
      artifacts/feature_columns_pretrain.json â€” Stage 1 feature list (no binance_ob_*)
      artifacts/feature_columns.json          â€” same (overwritten by Stage 2)

    Returns the pretrain checkpoint path.
    """
    print("\n" + "=" * 60)
    print("TRANSFER LEARNING â€” STAGE 1 (PRE-TRAIN on all markets, no Binance OB)")
    print("=" * 60)

    train_cfg   = config.raw["training"]
    SEQ_LEN     = int(train_cfg.get("seq_len", 12))
    split_cfg   = config.raw["data"]["train_val_test_split"]
    hidden_dim  = int(train_cfg.get("hidden_dim", 64))
    num_layers  = int(train_cfg.get("num_layers", 1))
    dropout     = float(train_cfg.get("dropout", 0.45))
    use_attention   = bool(train_cfg.get("use_attention", True))
    use_dual_output = bool(train_cfg.get("use_dual_output", False))

    records, feat_cols = _build_time_grid_records(
        config, seq_len=SEQ_LEN,
        stage_start_frac=0.0,
        stage_end_frac=float(train_cfg.get("max_train_time_frac", 0.30)),
        label_mode="resolution",
        horizon_steps=None,
        price_exclude=_PRICE_EXCLUDE,
        stage_name="pretrain",
        include_binance_ob=False,
        require_binance_ob=False,
    )
    if not records:
        raise RuntimeError("[pretrain] No records built â€” aborting Stage 1.")
    _feat_hash = _feature_columns_hash(feat_cols)
    _contract_version = str(config.raw.get("model", {}).get("contract_version", "vnext-seq-1"))

    input_dim = records[0][3].shape[1]
    n_markets = len(records)
    n_train_m = int(n_markets * split_cfg["train_frac"])
    n_val_m   = int(n_markets * split_cfg["val_frac"])
    train_recs = records[:n_train_m]
    val_recs   = records[n_train_m : n_train_m + n_val_m]
    val_slugs  = [r[0] for r in val_recs]
    print(f"  Split: {n_train_m} train / {n_val_m} val | input_dim={input_dim}")

    train_ticks = np.vstack([r[3] for r in train_recs])
    scaler = StandardScaler()
    scaler.fit(train_ticks)
    del train_ticks
    pretrain_scaler_path = config.artifacts_root / "feature_scaler_pretrain.pkl"
    joblib.dump(scaler, pretrain_scaler_path)

    # Save Stage 1 feature columns (no binance_ob_* columns).
    # Stage 2 will overwrite feature_columns.json with its expanded set.
    feat_cols_path = config.artifacts_root / "feature_columns.json"
    feat_cols_path.write_text(
        pd.Series(feat_cols).to_json(orient="values"), encoding="utf-8"
    )
    # Also save pretrain-specific copy so Stage 2 can compute the weight_ih expansion size.
    pretrain_feat_path = config.artifacts_root / "feature_columns_pretrain.json"
    pretrain_feat_path.write_text(
        pd.Series(feat_cols).to_json(orient="values"), encoding="utf-8"
    )
    print(f"  Feature columns ({len(feat_cols)}) saved â†’ {feat_cols_path} + feature_columns_pretrain.json")

    def _scale_recs(recs):
        return [(scaler.transform(r[3]).astype(np.float32), r[1], r[4], r[5]) for r in recs]

    scaled_train = _scale_recs(train_recs)
    scaled_val   = _scale_recs(val_recs)
    del records

    WINDOW_STRIDE = int(train_cfg.get("window_stride", 1))
    train_ds = LazyWindowDataset(scaled_train, seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
    val_ds   = LazyWindowDataset(scaled_val,   seq_len=SEQ_LEN, stride=WINDOW_STRIDE)

    train_labels = train_ds.all_labels()
    n_pos = float((train_labels == 1.0).sum())
    n_neg = float((train_labels == 0.0).sum())
    pw = min(max(n_neg / max(n_pos, 1.0), 0.5), 2.0)
    sample_weights = train_ds.all_sample_weights(
        n_neg / max(n_pos, 1.0), n_pos / max(n_neg, 1.0)
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights.tolist(), num_samples=len(train_labels), replacement=True
    )

    batch_size = int(train_cfg.get("batch_size", 256))
    kw = dict(pin_memory=True, num_workers=0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SequenceModel(
        input_dim=input_dim, hidden_dim=hidden_dim,
        num_layers=num_layers, dropout=dropout,
        use_attention=use_attention, use_dual_output=use_dual_output,
    ).to(device)

    lstm_recurrent_params = [p for n, p in model.named_parameters() if "weight_hh" in n]
    other_params          = [p for n, p in model.named_parameters() if "weight_hh" not in n]
    base_wd  = float(train_cfg.get("weight_decay", 0.003))
    base_lr  = float(train_cfg.get("learning_rate", 0.0005))
    optimizer = torch.optim.Adam([
        {"params": lstm_recurrent_params, "weight_decay": base_wd * 10},
        {"params": other_params,          "weight_decay": base_wd},
    ], lr=base_lr)

    label_smoothing  = float(train_cfg.get("label_smoothing", 0.10))
    _bce_loss_fn     = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device), reduction="none")
    alpha_sizing     = 0.0
    _alpha_warmup    = 5

    def _criterion(logits_or_tuple, targets):
        nonlocal alpha_sizing
        logits = logits_or_tuple[0] if isinstance(logits_or_tuple, tuple) else logits_or_tuple
        sizing = logits_or_tuple[1] if isinstance(logits_or_tuple, tuple) else None
        tgt = targets * (1 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0 else targets
        bce = _bce_loss_fn(logits, tgt).mean()
        if sizing is not None and alpha_sizing > 0:
            with torch.no_grad():
                correct = torch.sigmoid(logits.detach()).gt(0.5).eq(targets.gt(0.5)).float() * 2 - 1
            bce = bce + alpha_sizing * -(correct * torch.log(sizing.clamp(1e-6, 1 - 1e-6))).mean()
        return bce

    amp_scaler  = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    scheduler   = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    patience    = int(train_cfg.get("early_stopping_patience", 8))
    patience_ctr = 0
    best_val_loss = float("inf")
    best_composite = 0.0
    best_true_composite = float("-inf")
    _min_val_hit = float(train_cfg.get("min_val_hit_for_checkpoint", 0.52))
    _sym = resolve_symmetric_trading_params(config, strict=True)
    _edge_thresh = _sym.edge_threshold
    _long_edge = _sym.long_edge_threshold
    _short_edge = _sym.short_edge_threshold
    _true_min_trades = int(train_cfg.get("true_val_min_trades", 60))
    _true_max_dd = float(train_cfg.get("true_val_max_drawdown", 0.20))
    _weight_noise_sigma = float(train_cfg.get("weight_noise_sigma", 0.001))

    pretrain_path = config.artifacts_root / "checkpoint_pretrain.pt"

    for epoch in range(int(train_cfg.get("max_epochs", 300))):
        alpha_sizing = 0.0 if epoch < _alpha_warmup else 0.1
        model.train()
        if _weight_noise_sigma > 0:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if "weight" in name and param.requires_grad:
                        param.add_(torch.randn_like(param) * _weight_noise_sigma)
        train_loss = 0.0
        for xb, yb, *_ in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if yb.dim() == 1: yb = yb.unsqueeze(1)
            optimizer.zero_grad()
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(xb); loss = _criterion(out, yb)
            else:
                out = model(xb); loss = _criterion(out, yb)
            if amp_scaler:
                amp_scaler.scale(loss).backward(); amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_scaler.step(optimizer); amp_scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= max(len(train_loader.dataset), 1)

        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for xb, yb, *_ in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                if yb.dim() == 1: yb = yb.unsqueeze(1)
                out = model(xb); loss = _criterion(out, yb)
                logits = out[0] if isinstance(out, tuple) else out
                val_loss += loss.item() * xb.size(0)
                val_correct += logits.sigmoid().gt(0.5).float().eq(yb).sum().item()
                val_total += yb.numel()
        val_loss /= max(len(val_loader.dataset), 1)
        val_acc = val_correct / val_total if val_total else 0.0

        ts = _simulate_val_trading(
            model, scaled_val, SEQ_LEN, device,
            edge_threshold=_edge_thresh,
            long_edge_threshold=_long_edge,
            short_edge_threshold=_short_edge,
        )
        val_hit, val_pf, val_n = ts["val_hit_rate"], ts["val_pf"], ts["val_n_trades"]
        scheduler.step(val_loss)
        print(f"  [pretrain] Ep {epoch+1:3d}: train={train_loss:.4f} val={val_loss:.4f} "
              f"acc={val_acc:.3f} hit={val_hit:.3f} PF={val_pf:.2f} n={val_n}")

        val_pf_norm = min(val_pf, 3.0) / 3.0
        composite = (0.7 * val_hit + 0.3 * val_pf_norm) if (val_n >= 5 and val_hit >= _min_val_hit) else 0.0
        true_metrics = None
        true_comp = float("-inf")
        candidate_proxy = (composite > best_composite and val_n >= 5 and val_hit >= _min_val_hit) or \
                          (val_n < 5 and val_loss < best_val_loss)
        if candidate_proxy:
            true_metrics = _run_true_val_backtest(
                config=config, model=model, input_dim=input_dim,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                use_attention=use_attention, use_dual_output=use_dual_output,
                val_slugs=val_slugs, temp_name="_tmp_pretrain_val_model.pt",
            )
            true_comp = _true_val_composite(
                profit_factor=true_metrics["profit_factor"],
                sharpe=true_metrics["sharpe"],
                total_return=true_metrics["total_return"],
                n_trades=true_metrics["n_trades"],
                max_drawdown=true_metrics["max_drawdown"],
                min_trades=_true_min_trades,
                max_drawdown_limit=_true_max_dd,
            )
            print(
                f"    [pretrain true-val] PF={true_metrics['profit_factor']:.2f} "
                f"Sharpe={true_metrics['sharpe']:.3f} Ret={true_metrics['total_return']*100:.2f}% "
                f"Trades={true_metrics['n_trades']} DD={true_metrics['max_drawdown']*100:.2f}% "
                f"Score={true_comp:.3f}"
            )

        improved = (true_comp > best_true_composite) or \
                   (best_true_composite == float("-inf") and val_loss < best_val_loss)
        if val_loss < best_val_loss: best_val_loss = val_loss
        if composite > best_composite: best_composite = composite
        if true_comp > best_true_composite:
            best_true_composite = true_comp
        if improved:
            patience_ctr = 0
            save_checkpoint(pretrain_path, model, input_dim,
                            hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                            use_attention=use_attention, use_dual_output=use_dual_output,
                            model_contract_version=_contract_version,
                            feature_columns_hash=_feat_hash,
                            target_type="resolution")
            print(f"    â†’ [pretrain] Saved (proxy={composite:.3f}, true={true_comp:.3f})")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  [pretrain] Early stopping at epoch {epoch+1}.")
                break

    print(f"[pretrain] Done â†’ {pretrain_path}")
    return pretrain_path


def _run_finetune_stage(config: Config, pretrain_path: Path) -> "TrainResult":
    """
    Stage 2 of transfer learning: fine-tune on ~500 markets with real Binance OB data.

    - Only uses markets that have all 4 data sources: poly ticks, poly OB, Binance ticks,
      AND Binance OB (require_binance_ob=True).
    - Loads Stage 1 pretrained weights and expands weight_ih to accommodate the new
      binance_ob_* feature columns (appended at the end of the feature list).
    - New binance_ob input columns are initialized with small random weights; all other
      Stage 1 weights are loaded exactly (no loss of pretrained representations).
    - Uses differential learning rates: finetune_lr for ih/other, 1e-5 for hh.
    - Saves final checkpoint â†’ artifacts/sequence_model_reg.pt
    - Saves Stage 2 feature columns â†’ artifacts/feature_columns.json (overrides Stage 1)
    - Re-fits scaler on finetune train split â†’ artifacts/feature_scaler.pkl
    """
    from NN_Poly_bot.data.loader import get_complete_market_slugs
    print("\n" + "=" * 60)
    print("TRANSFER LEARNING â€” STAGE 2 (FINE-TUNE on Binance OB markets)")
    print("=" * 60)

    train_cfg   = config.raw["training"]
    SEQ_LEN     = int(train_cfg.get("seq_len", 12))
    split_cfg   = config.raw["data"]["train_val_test_split"]
    hidden_dim  = int(train_cfg.get("hidden_dim", 64))
    num_layers  = int(train_cfg.get("num_layers", 1))
    dropout     = float(train_cfg.get("dropout", 0.45))
    use_attention   = bool(train_cfg.get("use_attention", True))
    use_dual_output = bool(train_cfg.get("use_dual_output", False))
    base_lr     = float(train_cfg.get("learning_rate", 0.0005))
    lr_ratio    = float(train_cfg.get("lr_finetune_ratio", 0.2))
    finetune_lr = base_lr * lr_ratio  # e.g. 0.0001

    # ~500 markets that have ALL 4 data sources (poly, poly OB, Binance ticks, Binance OB)
    ob_slugs = get_complete_market_slugs(config, require_binance_ob=True)
    print(f"  Stage 2 markets: {len(ob_slugs)} (all 4 data sources: poly+polyOB+btc+btcOB)")
    if not ob_slugs:
        print("  [WARN] No Binance OB markets found â€” Stage 2 skipped, using pretrain as final.")
        from NN_Poly_bot.training.checkpoints import load_checkpoint as _lc
        ckpt = _lc(pretrain_path)
        final_path = config.artifacts_root / "sequence_model_reg.pt"
        shutil.copy2(pretrain_path, final_path)
        joblib.dump(
            joblib.load(config.artifacts_root / "feature_scaler_pretrain.pkl"),
            config.artifacts_root / "feature_scaler.pkl",
        )
        return TrainResult(model_path=final_path, input_dim=ckpt.input_dim, seq_len=SEQ_LEN)

    records, feat_cols = _build_time_grid_records(
        config, seq_len=SEQ_LEN,
        stage_start_frac=0.0,
        stage_end_frac=float(train_cfg.get("max_train_time_frac", 0.30)),
        label_mode="resolution",
        horizon_steps=None,
        price_exclude=_PRICE_EXCLUDE,
        stage_name="finetune",
        include_binance_ob=True,
        require_binance_ob=True,
    )
    if not records:
        raise RuntimeError("[finetune] No records built â€” aborting Stage 2.")
    _feat_hash = _feature_columns_hash(feat_cols)
    _contract_version = str(config.raw.get("model", {}).get("contract_version", "vnext-seq-1"))

    input_dim = records[0][3].shape[1]

    # Save Stage 2 feature columns (includes binance_ob_* at the end).
    # This overwrites the Stage 1 feature_columns.json so live inference uses the
    # full Stage 2 feature set.
    (config.artifacts_root / "feature_columns.json").write_text(
        pd.Series(feat_cols).to_json(orient="values"), encoding="utf-8"
    )
    (config.artifacts_root / "target_type.json").write_text(
        json.dumps({"target": "resolution"}), encoding="utf-8"
    )
    print(f"  Stage 2 feature columns ({len(feat_cols)}) saved â†’ feature_columns.json")
    n_markets = len(records)
    n_train_m = int(n_markets * split_cfg["train_frac"])
    n_val_m   = int(n_markets * split_cfg["val_frac"])
    train_recs = records[:n_train_m]
    val_recs   = records[n_train_m : n_train_m + n_val_m]
    val_slugs  = [r[0] for r in val_recs]
    print(f"  Split: {n_train_m} train / {n_val_m} val | input_dim={input_dim}")

    # Re-fit scaler on finetune train split (handles non-zero OB column stats)
    train_ticks = np.vstack([r[3] for r in train_recs])
    scaler = StandardScaler()
    scaler.fit(train_ticks)
    del train_ticks
    joblib.dump(scaler, config.artifacts_root / "feature_scaler.pkl")
    print(f"  Finetune scaler saved â†’ {config.artifacts_root / 'feature_scaler.pkl'}")

    def _scale_recs(recs):
        return [(scaler.transform(r[3]).astype(np.float32), r[1], r[4], r[5]) for r in recs]

    scaled_train = _scale_recs(train_recs)
    scaled_val   = _scale_recs(val_recs)
    del records

    WINDOW_STRIDE = int(train_cfg.get("window_stride", 1))
    train_ds = LazyWindowDataset(scaled_train, seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
    val_ds   = LazyWindowDataset(scaled_val,   seq_len=SEQ_LEN, stride=WINDOW_STRIDE)

    train_labels = train_ds.all_labels()
    n_pos = float((train_labels == 1.0).sum())
    n_neg = float((train_labels == 0.0).sum())
    pw = min(max(n_neg / max(n_pos, 1.0), 0.5), 2.0)
    sample_weights = train_ds.all_sample_weights(
        n_neg / max(n_pos, 1.0), n_pos / max(n_neg, 1.0)
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights.tolist(), num_samples=len(train_labels), replacement=True
    )
    batch_size = int(train_cfg.get("batch_size", 256))
    kw = dict(pin_memory=True, num_workers=0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SequenceModel(
        input_dim=input_dim, hidden_dim=hidden_dim,
        num_layers=num_layers, dropout=dropout,
        use_attention=use_attention, use_dual_output=use_dual_output,
    ).to(device)

    # Load pretrained weights, expanding weight_ih for the new binance_ob_* input columns.
    # Stage 1 trained without binance_ob_* features; Stage 2 appends them at the end of the
    # feature list. We copy Stage 1 weight_ih and initialise the new columns with small noise
    # so the LSTM can learn OB feature projections from scratch without disturbing Stage 1
    # recurrent representations in weight_hh.
    from NN_Poly_bot.training.checkpoints import load_checkpoint as _lc
    pretrain_ckpt = _lc(pretrain_path)
    pretrain_dim  = pretrain_ckpt.input_dim
    if pretrain_dim != input_dim:
        n_new = input_dim - pretrain_dim
        if n_new < 0:
            raise RuntimeError(
                f"[finetune] Stage 2 input_dim ({input_dim}) < Stage 1 ({pretrain_dim}). "
                "Feature set mismatch â€” ensure Stage 1 ran without binance_ob features."
            )
        expanded_sd: dict = {}
        for name, tensor in pretrain_ckpt.state_dict.items():
            if "weight_ih" in name and tensor.shape[1] == pretrain_dim:
                # Append small-noise columns for the new binance_ob inputs
                new_cols = torch.randn(tensor.shape[0], n_new) * 0.01
                expanded_sd[name] = torch.cat([tensor, new_cols], dim=1)
            else:
                expanded_sd[name] = tensor
        model.load_state_dict(expanded_sd, strict=True)
        print(f"  Loaded pretrained weights: expanded weight_ih {pretrain_dim}â†’{input_dim} "
              f"(+{n_new} binance_ob columns, small-random init)")
    else:
        model.load_state_dict(pretrain_ckpt.state_dict, strict=True)
        print(f"  Loaded pretrained weights (no dim change, input_dim={input_dim})")

    # Differential learning rates:
    # - LSTM input weights (weight_ih_l*): use finetune_lr â€” must learn new OB features
    # - LSTM recurrent weights (weight_hh_l*): very small LR (1e-5) â€” preserve Stage 1 recurrent state
    # - All other params (FC, attention): use finetune_lr
    # This avoids the freeze-weight_ih bug while still preserving Stage 1 representations.
    lstm_ih_params       = [p for n, p in model.named_parameters() if "weight_ih" in n]
    lstm_hh_params       = [p for n, p in model.named_parameters() if "weight_hh" in n]
    other_params         = [p for n, p in model.named_parameters()
                            if "weight_ih" not in n and "weight_hh" not in n]
    base_wd = float(train_cfg.get("weight_decay", 0.003))
    optimizer = torch.optim.Adam([
        {"params": lstm_ih_params,  "lr": finetune_lr,        "weight_decay": base_wd},
        {"params": lstm_hh_params,  "lr": 1e-5,               "weight_decay": base_wd * 10},
        {"params": other_params,    "lr": finetune_lr,        "weight_decay": base_wd},
    ])
    print(f"  Differential LRs: ih={finetune_lr:.1e}, hh=1e-5, other={finetune_lr:.1e}")

    label_smoothing  = float(train_cfg.get("label_smoothing", 0.10))
    _bce_loss_fn     = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device), reduction="none")
    alpha_sizing     = 0.0
    _alpha_warmup    = 5

    def _criterion(logits_or_tuple, targets):
        nonlocal alpha_sizing
        logits = logits_or_tuple[0] if isinstance(logits_or_tuple, tuple) else logits_or_tuple
        sizing = logits_or_tuple[1] if isinstance(logits_or_tuple, tuple) else None
        tgt = targets * (1 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0 else targets
        bce = _bce_loss_fn(logits, tgt).mean()
        if sizing is not None and alpha_sizing > 0:
            with torch.no_grad():
                correct = torch.sigmoid(logits.detach()).gt(0.5).eq(targets.gt(0.5)).float() * 2 - 1
            bce = bce + alpha_sizing * -(correct * torch.log(sizing.clamp(1e-6, 1 - 1e-6))).mean()
        return bce

    amp_scaler  = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    scheduler   = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    patience    = int(train_cfg.get("early_stopping_patience", 8))
    patience_ctr = 0
    best_val_loss = float("inf")
    best_composite = 0.0
    best_true_composite = float("-inf")
    _min_val_hit = float(train_cfg.get("min_val_hit_for_checkpoint", 0.52))
    _sym = resolve_symmetric_trading_params(config, strict=True)
    _edge_thresh = _sym.edge_threshold
    _long_edge = _sym.long_edge_threshold
    _short_edge = _sym.short_edge_threshold
    _true_min_trades = int(train_cfg.get("true_val_min_trades", 60))
    _true_max_dd = float(train_cfg.get("true_val_max_drawdown", 0.20))
    _weight_noise_sigma = float(train_cfg.get("weight_noise_sigma", 0.001))

    final_path = config.artifacts_root / "sequence_model_reg.pt"

    for epoch in range(int(train_cfg.get("max_epochs", 300))):
        alpha_sizing = 0.0 if epoch < _alpha_warmup else 0.1
        model.train()
        if _weight_noise_sigma > 0:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if "weight" in name and param.requires_grad:
                        param.add_(torch.randn_like(param) * _weight_noise_sigma)
        train_loss = 0.0
        for xb, yb, *_ in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if yb.dim() == 1: yb = yb.unsqueeze(1)
            optimizer.zero_grad()
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(xb); loss = _criterion(out, yb)
            else:
                out = model(xb); loss = _criterion(out, yb)
            if amp_scaler:
                amp_scaler.scale(loss).backward(); amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_scaler.step(optimizer); amp_scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= max(len(train_loader.dataset), 1)

        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for xb, yb, *_ in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                if yb.dim() == 1: yb = yb.unsqueeze(1)
                out = model(xb); loss = _criterion(out, yb)
                logits = out[0] if isinstance(out, tuple) else out
                val_loss += loss.item() * xb.size(0)
                val_correct += logits.sigmoid().gt(0.5).float().eq(yb).sum().item()
                val_total += yb.numel()
        val_loss /= max(len(val_loader.dataset), 1)
        val_acc = val_correct / val_total if val_total else 0.0

        ts = _simulate_val_trading(
            model, scaled_val, SEQ_LEN, device,
            edge_threshold=_edge_thresh,
            long_edge_threshold=_long_edge,
            short_edge_threshold=_short_edge,
        )
        val_hit, val_pf, val_n = ts["val_hit_rate"], ts["val_pf"], ts["val_n_trades"]
        scheduler.step(val_loss)
        print(f"  [finetune] Ep {epoch+1:3d}: train={train_loss:.4f} val={val_loss:.4f} "
              f"acc={val_acc:.3f} hit={val_hit:.3f} PF={val_pf:.2f} n={val_n}")

        val_pf_norm = min(val_pf, 3.0) / 3.0
        composite = (0.7 * val_hit + 0.3 * val_pf_norm) if (val_n >= 5 and val_hit >= _min_val_hit) else 0.0
        true_comp = float("-inf")
        candidate_proxy = (composite > best_composite and val_n >= 5 and val_hit >= _min_val_hit) or \
                          (val_n < 5 and val_loss < best_val_loss)
        if candidate_proxy:
            true_metrics = _run_true_val_backtest(
                config=config, model=model, input_dim=input_dim,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                use_attention=use_attention, use_dual_output=use_dual_output,
                val_slugs=val_slugs, temp_name="_tmp_finetune_val_model.pt",
            )
            true_comp = _true_val_composite(
                profit_factor=true_metrics["profit_factor"],
                sharpe=true_metrics["sharpe"],
                total_return=true_metrics["total_return"],
                n_trades=true_metrics["n_trades"],
                max_drawdown=true_metrics["max_drawdown"],
                min_trades=_true_min_trades,
                max_drawdown_limit=_true_max_dd,
            )
            print(
                f"    [finetune true-val] PF={true_metrics['profit_factor']:.2f} "
                f"Sharpe={true_metrics['sharpe']:.3f} Ret={true_metrics['total_return']*100:.2f}% "
                f"Trades={true_metrics['n_trades']} DD={true_metrics['max_drawdown']*100:.2f}% "
                f"Score={true_comp:.3f}"
            )
        improved = (true_comp > best_true_composite) or \
                   (best_true_composite == float("-inf") and val_loss < best_val_loss)
        if val_loss < best_val_loss: best_val_loss = val_loss
        if composite > best_composite: best_composite = composite
        if true_comp > best_true_composite:
            best_true_composite = true_comp
        if improved:
            patience_ctr = 0
            save_checkpoint(final_path, model, input_dim,
                            hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                            use_attention=use_attention, use_dual_output=use_dual_output,
                            model_contract_version=_contract_version,
                            feature_columns_hash=_feat_hash,
                            target_type="resolution")
            print(f"    â†’ [finetune] Saved (proxy={composite:.3f}, true={true_comp:.3f})")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  [finetune] Early stopping at epoch {epoch+1}.")
                break

    # Temperature scaling on finetune val split
    val_logits_list = []
    val_labels_list = []
    model.eval()
    with torch.no_grad():
        for (X_m, y_m, _) in scaled_val:
            n_rows = X_m.shape[0]
            if n_rows < SEQ_LEN:
                continue
            for end_idx in range(SEQ_LEN - 1, n_rows):
                window = torch.as_tensor(X_m[end_idx - SEQ_LEN + 1 : end_idx + 1],
                                         dtype=torch.float32).unsqueeze(0).to(device)
                out = model(window)
                logit = out[0] if isinstance(out, tuple) else out
                val_logits_list.append(logit.cpu().squeeze().item())
                val_labels_list.append(float(y_m))
    if val_logits_list:
        val_logits_t = torch.tensor(val_logits_list, dtype=torch.float32)
        val_labels_t = torch.tensor(val_labels_list, dtype=torch.float32)
        temperature = _fit_temperature_scaling_from_tensors(val_logits_t, val_labels_t)
        _t_json = {"mode": "platt", "a": temperature, "b": 0.0, "temperature": temperature}
        (config.artifacts_root / "temperature.json").write_text(
            json.dumps(_t_json), encoding="utf-8"
        )
        print(f"  [finetune] Temperature scaling: T={temperature:.4f}")

    print(f"[finetune] Done â†’ {final_path}")
    return TrainResult(model_path=final_path, input_dim=input_dim, seq_len=SEQ_LEN)


def train_baseline(config: Config, seed: int = 42, arch_type: str = "lstm",
                   preloaded_data=None) -> TrainResult:

    set_global_seed(seed)
    train_cfg  = config.raw["training"]
    SEQ_LEN    = int(train_cfg.get("seq_len", 20))
    split_cfg  = config.raw["data"]["train_val_test_split"]
    data_cfg   = config.raw.get("data", {})
    hidden_dim     = int(train_cfg.get("hidden_dim", 64))
    num_layers     = int(train_cfg.get("num_layers", 1))
    dropout        = float(train_cfg.get("dropout", 0.5))
    use_attention   = bool(train_cfg.get("use_attention", False))
    use_dual_output = bool(train_cfg.get("use_dual_output", False))
    use_resolution = bool(
        data_cfg.get("use_resolution_target", False)
        or str(train_cfg.get("target_type", "")).lower() == "resolution"
    )

    val_slugs: list[str] = []

    if use_resolution:
        # ----------------------------------------------------------------
        # Tri-modal time-grid resolution path.
        # Loads complete markets (poly+ob+binance) and builds 60-step grids.
        # ----------------------------------------------------------------
        config.artifacts_root.mkdir(parents=True, exist_ok=True)

        require_all_data = bool(config.raw.get("data", {}).get("require_all_data", False))
        if require_all_data:
            if preloaded_data is not None:
                # Reuse records from train_ensemble — skips ~5-10 min of JSON I/O per member
                records, feat_cols = preloaded_data
                print(f"[train:{arch_type}:{seed}] Using preloaded data ({len(records)} markets)")
            else:
                print("[train] Using time-grid pipeline (poly+ob+btc ticks)")
                records, feat_cols = _build_time_grid_records(
                    config, seq_len=SEQ_LEN,
                    # Default early-stage params (resolution label, first 30% of steps)
                    stage_start_frac=0.0,
                    stage_end_frac=float(train_cfg.get("max_train_time_frac", 0.30)),
                    label_mode="resolution",
                    horizon_steps=None,
                    price_exclude=_PRICE_EXCLUDE,
                    stage_name="baseline",
                )
        else:
            # Legacy tick-based path (backward compat for non-tri-modal runs)
            ob_only = bool(config.raw.get("training", {}).get("ob_only", False))
            parquet_path = config.artifacts_root / "btc_5m_preprocessed.parquet"
            merged = None
            _need_rebuild = not parquet_path.exists()
            if not _need_rebuild:
                try:
                    merged = pd.read_parquet(parquet_path)
                    if "market_slug" not in merged.columns:
                        _need_rebuild = True
                except Exception:
                    _need_rebuild = True
            if _need_rebuild:
                allowed_slugs: set[str] | None = None
                if ob_only:
                    from NN_Poly_bot.data.loader import _iter_json_files
                    ob_files = _iter_json_files(config.order_books_dir, max_files=None)
                    allowed_slugs = {f.stem.replace("_OB", "") for f in ob_files}
                    print(f"[train] ob_only: restricting tick load to {len(allowed_slugs)} OB slugs")
                merged = build_preprocessed_dataset(config, allowed_slugs=allowed_slugs)
                if config.raw.get("data", {}).get("max_files") is None:
                    save_preprocessed_dataset(config, merged)
            records, feat_cols = _build_market_records(merged, config, seq_len=SEQ_LEN)
            del merged

        if not records:
            raise RuntimeError(
                f"No training records found. Check that data exists in:\n"
                f"  - {config.full_ticks_dir} (files: *_FULL.json)\n"
                f"  - {config.order_books_dir} (files: *_OB.json)\n"
                f"  - {config.binance_ticks_dir} (files: *.json)\n"
                f"All three sources must have matching markets."
            )

        (config.artifacts_root / "feature_columns.json").write_text(
            pd.Series(feat_cols).to_json(orient="values"), encoding="utf-8"
        )
        (config.artifacts_root / "target_type.json").write_text(
            json.dumps({"target": "resolution"}), encoding="utf-8"
        )
        _feat_hash = _feature_columns_hash(feat_cols)
        _contract_version = str(config.raw.get("model", {}).get("contract_version", "vnext-seq-1"))

        input_dim = records[0][3].shape[1]

        # ---- Market-level temporal split ----
        n_markets = len(records)
        n_train_m = int(n_markets * split_cfg["train_frac"])
        n_val_m   = int(n_markets * split_cfg["val_frac"])
        n_test_m  = n_markets - n_train_m - n_val_m

        train_recs = records[:n_train_m]
        val_recs   = records[n_train_m : n_train_m + n_val_m]
        test_recs  = records[n_train_m + n_val_m :]
        val_slugs  = [r[0] for r in val_recs]
        raw_train_recs = list(train_recs)

        # Apply recent-data upweighting to training records only (not val/test)
        _upweight_frac = float(train_cfg.get("recent_data_upweight_frac", 0.0))
        _upweight_mult = float(train_cfg.get("recent_data_upweight_multiplier", 1.0))
        if _upweight_frac > 0.0 and _upweight_mult != 1.0:
            _n_upweight = max(1, int(len(train_recs) * _upweight_frac))
            _cutoff = len(train_recs) - _n_upweight
            train_recs = (
                list(train_recs[:_cutoff])
                + [(r[0], r[1], r[2], r[3], r[4] * _upweight_mult) for r in train_recs[_cutoff:]]
            )
            print(f"[train] Recent-data upweight: last {_n_upweight}/{n_train_m} train markets "
                  f"x{_upweight_mult:.1f} confidence (cutoff at market idx {_cutoff})")

        print(
            f"[train] Market-level split: {n_train_m} train / {n_val_m} val / "
            f"{n_test_m} test markets"
        )
        tr_yes, tr_no = _label_counts(train_recs)
        va_yes, va_no = _label_counts(val_recs)
        te_yes, te_no = _label_counts(test_recs)
        print(
            f"[train] Label balance (market-level): "
            f"train YES={tr_yes} NO={tr_no} | "
            f"val YES={va_yes} NO={va_no} | "
            f"test YES={te_yes} NO={te_no}"
        )
        if bool(train_cfg.get("balance_train_labels", True)):
            rebalanced = _rebalance_records_by_label(train_recs, seed=42)
            rb_yes, rb_no = _label_counts(rebalanced)
            print(
                f"[train] Rebalanced train labels: YES={rb_yes} NO={rb_no} "
                f"(from YES={tr_yes} NO={tr_no})"
            )
            train_recs = rebalanced

        # Save market split for backtester test-market-only mode
        split_info = {
            "train_market_ids": [r[2] for r in raw_train_recs],
            "val_market_ids":   [r[2] for r in val_recs],
            "test_market_ids":  [r[2] for r in test_recs],
            "train_slugs":      [r[0] for r in raw_train_recs],
            "val_slugs":        [r[0] for r in val_recs],
            "test_slugs":       [r[0] for r in test_recs],
        }
        (config.artifacts_root / "market_split.json").write_text(
            json.dumps(split_info), encoding="utf-8"
        )

        # Fit scaler on train tick ROWS only
        train_ticks = np.vstack([r[3] for r in train_recs])
        scaler = StandardScaler()
        scaler.fit(train_ticks)
        del train_ticks
        joblib.dump(scaler, config.artifacts_root / "feature_scaler.pkl")
        print(f"Saved feature scaler to {config.artifacts_root / 'feature_scaler.pkl'}")

        def _scale_recs(recs):
            return [
                (scaler.transform(r[3]).astype(np.float32), r[1], r[4])
                for r in recs
            ]

        scaled_train = _scale_recs(train_recs)
        scaled_val   = _scale_recs(val_recs)
        scaled_test  = _scale_recs(test_recs)
        del records

        WINDOW_STRIDE = int(train_cfg.get("window_stride", 3))
        train_ds = LazyWindowDataset(scaled_train, seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
        val_ds   = LazyWindowDataset(scaled_val,   seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
        test_ds  = LazyWindowDataset(scaled_test,  seq_len=SEQ_LEN, stride=WINDOW_STRIDE)

        print(
            f"[train] Window counts: train={len(train_ds):,} val={len(val_ds):,} "
            f"test={len(test_ds):,}"
        )
        print(f"[train] Features ({len(feat_cols)}): {feat_cols}")

        train_labels = train_ds.all_labels()
        n_pos = float((train_labels == 1.0).sum())
        n_neg = float((train_labels == 0.0).sum())
        weight_pos = n_neg / max(n_pos, 1.0)
        weight_neg = n_pos / max(n_neg, 1.0)
        sample_weights = train_ds.all_sample_weights(weight_pos, weight_neg)
        sampler = WeightedRandomSampler(
            weights=sample_weights.tolist(),
            num_samples=len(train_labels),
            replacement=True,
        )
        conf_values = [r[2] for r in scaled_train]
        print(f"[train] WeightedRandomSampler: pos_weight={weight_pos:.3f} neg_weight={weight_neg:.3f}")
        print(f"[train] Label balance: YES={n_pos/(n_pos+n_neg):.3f}  NO={n_neg/(n_pos+n_neg):.3f}")
        print(f"[train] Resolution confidence: mean={np.mean(conf_values):.3f}  "
              f"min={np.min(conf_values):.3f}  max={np.max(conf_values):.3f}  "
              f"(markets with conf>0.5: {sum(c>0.5 for c in conf_values)}/{len(conf_values)})")

        batch_size = int(train_cfg["batch_size"])
        kw = dict(pin_memory=True, num_workers=2, persistent_workers=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, **kw)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw)
        test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kw)

        # pos_weight for composite loss (computed from train split)
        pw = n_neg / max(n_pos, 1.0)
        pw = min(max(pw, 0.5), 2.0)

    else:
        # ---- Legacy regression path (unchanged) ----
        X_data, y_data, input_dim, feat_cols, _ = _load_or_build_training_data(config, seq_len=SEQ_LEN)
        print(f"[train] X={X_data.shape}  y={y_data.shape}  input_dim={input_dim}")
        print(f"[train] Features ({len(feat_cols)}): {feat_cols}")
        print(f"[train] Label balance (raw): YES={y_data.mean():.3f}  NO={1-y_data.mean():.3f}")

        dataset = HistoricalDataset(
            X=X_data.astype(np.float32), y=y_data.astype(np.float32), seq_len=SEQ_LEN,
        )
        train_loader, val_loader, test_loader = _make_dataloaders(
            dataset, batch_size=int(train_cfg["batch_size"]),
            train_frac=split_cfg["train_frac"], val_frac=split_cfg["val_frac"], seq_len=SEQ_LEN,
        )
        pw = None

    print(f"[train] Splits -- train:{len(train_loader.dataset)}, "
          f"val:{len(val_loader.dataset)}, test:{len(test_loader.dataset)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    print(f"[train] Architecture: {arch_type}")
    model = build_model(
        arch_type=arch_type,
        input_dim=input_dim,
        config=config,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        use_attention=use_attention,
        use_dual_output=use_dual_output,
    ).to(device)

    # Asymmetric L2: stronger weight_decay on LSTM recurrent weights (weight_hh)
    # to prevent memorization of market-specific sequences.
    lstm_recurrent_params = [
        p for n, p in model.named_parameters() if "weight_hh" in n
    ]
    other_params = [
        p for n, p in model.named_parameters() if "weight_hh" not in n
    ]
    base_wd = float(train_cfg.get("weight_decay", 0.0005))
    optimizer = torch.optim.Adam([
        {"params": lstm_recurrent_params, "weight_decay": base_wd * 10},  # 10x on recurrent
        {"params": other_params,          "weight_decay": base_wd},
    ], lr=float(train_cfg["learning_rate"]))

    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))

    if use_resolution:
        use_composite = bool(train_cfg.get("use_composite_loss", True))
        focal_gamma = float(train_cfg.get("composite_focal_gamma", 1.5))
        ret_weight_frac = float(train_cfg.get("composite_return_weight_frac", 0.3))
        _cost_lambda = float(train_cfg.get("cost_aware_loss_lambda", 0.0))
        _cost_fee_thresh = float(train_cfg.get("cost_aware_fee_threshold", 0.04))
        payoff_lambda = float(train_cfg.get("payoff_aware_loss_lambda", 0.0))
        _loss_desc = "Composite (Focal+Return-weighted)" if use_composite else "BCE"
        if _cost_lambda > 0:
            _loss_desc += f" + cost-aware(lambda={_cost_lambda}, fee={_cost_fee_thresh})"
        if payoff_lambda > 0:
            _loss_desc += f" + payoff-aware(lambda={payoff_lambda})"
        print(f"[train] Loss: {_loss_desc} + label_smoothing={label_smoothing:.2f}")
        print(f"[train] pos_weight={pw:.4f}")
        print(f"[train] Asymmetric L2: recurrent_wd={base_wd*10:.4f} other_wd={base_wd:.4f}")

        def criterion(logits_or_tuple, targets, prices=None):  # type: ignore[assignment]
            logits = logits_or_tuple[0] if isinstance(logits_or_tuple, tuple) else logits_or_tuple
            tgt = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0 else targets
            if use_composite:
                return _composite_loss(logits, tgt, pos_weight=pw,
                                       focal_gamma=focal_gamma,
                                       return_weight_frac=ret_weight_frac,
                                       cost_aware_lambda=_cost_lambda,
                                       cost_aware_fee_threshold=_cost_fee_thresh,
                                       payoff_aware_lambda=payoff_lambda,
                                       prices=prices)
            _bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device), reduction="none")
            return _bce(logits, tgt).mean()
    else:
        criterion = nn.MSELoss()

    amp_scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    best_val_loss    = float("inf")
    patience         = int(train_cfg.get("early_stopping_patience", 10))
    patience_ctr     = 0
    model_path       = config.artifacts_root / "sequence_model_reg.pt"
    _sym = resolve_symmetric_trading_params(config, strict=True)
    _edge_threshold = _sym.edge_threshold
    _long_edge = _sym.long_edge_threshold
    _short_edge = _sym.short_edge_threshold
    # Minimum val hit rate required before saving a checkpoint.
    # Prevents selecting models that got 3/3 on val but are random on test.
    _min_val_hit     = float(train_cfg.get("min_val_hit_for_checkpoint", 0.50))
    _true_min_trades = int(train_cfg.get("true_val_min_trades", 60))
    _true_max_dd = float(train_cfg.get("true_val_max_drawdown", 0.20))
    _true_val_warmup = int(train_cfg.get("true_val_warmup_epochs", 0))
    best_true_composite = float("-inf")
    _best_val_loss_epoch = -1   # epoch that produced the best warmup checkpoint
    _checkpoint_saved = False   # True once any valid checkpoint has been written

    # Clean up old snapshot artifacts from previous ensemble runs.
    for old_snap in config.artifacts_root.glob("sequence_model_snap_ep*.pt"):
        old_snap.unlink(missing_ok=True)
    (config.artifacts_root / "ensemble_manifest.json").unlink(missing_ok=True)

    # Weight noise sigma for regularization
    _weight_noise_sigma = float(train_cfg.get("weight_noise_sigma", 0.001))

    for epoch in range(int(train_cfg["max_epochs"])):
        model.train()

        # Gaussian weight noise injection (implicit L2 regularizer)
        if _weight_noise_sigma > 0:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if "weight" in name and param.requires_grad:
                        param.add_(torch.randn_like(param) * _weight_noise_sigma)

        train_loss = 0.0
        for xb, yb, pb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            pb = pb.to(device, non_blocking=True)
            if yb.dim() == 1: yb = yb.unsqueeze(1)
            if pb.dim() == 1: pb = pb.unsqueeze(1)
            optimizer.zero_grad()
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(xb)
                    loss = criterion(logits, yb, pb)
            else:
                logits = model(xb)
                loss = criterion(logits, yb, pb)
            if amp_scaler:
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_scaler.step(optimizer); amp_scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        val_pred_yes = 0
        with torch.no_grad():
            for xb, yb, pb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pb = pb.to(device, non_blocking=True)
                if yb.dim() == 1: yb = yb.unsqueeze(1)
                if pb.dim() == 1: pb = pb.unsqueeze(1)
                if device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        preds = model(xb)
                        loss = criterion(preds, yb, pb)
                else:
                    preds = model(xb)
                    loss = criterion(preds, yb, pb)
                val_loss    += loss.item() * xb.size(0)
                _logits      = preds[0] if isinstance(preds, tuple) else preds
                pred_binary  = _logits.sigmoid().gt(0.5).float()
                val_correct += (pred_binary == yb).sum().item()
                val_pred_yes += pred_binary.sum().item()
                val_total   += yb.numel()
        val_loss /= len(val_loader.dataset)
        val_acc   = val_correct / val_total if val_total else 0.0
        pred_yes_pct = 100 * val_pred_yes / val_total if val_total else 0.0

        # Trading-based validation: symmetric single edge_threshold
        trade_stats = _simulate_val_trading(
            model, scaled_val, SEQ_LEN, device,
            edge_threshold=_edge_threshold,
            long_edge_threshold=_long_edge,
            short_edge_threshold=_short_edge,
        )
        val_hit  = trade_stats["val_hit_rate"]
        val_pf   = trade_stats["val_pf"]
        val_n    = trade_stats["val_n_trades"]
        val_nL   = trade_stats["val_n_long"]
        val_nS   = trade_stats["val_n_short"]

        scheduler.step(val_loss)
        print(f"Epoch {epoch+1:3d}: train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  pred_YES={pred_yes_pct:.1f}%  "
              f"val_hit={val_hit:.3f}  val_PF={val_pf:.2f}  trades={val_n}(L={val_nL},S={val_nS})")

        # Early stopping is coupled to val_loss: patience_ctr increments on every epoch
        # without val_loss improvement; training stops after `patience` consecutive
        # non-improvements. On each val_loss improvement, run the full backtest and
        # save if this is the best true-val score seen so far.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr = 0

            if use_resolution and epoch >= _true_val_warmup:
                true_metrics = _run_true_val_backtest(
                    config=config, model=model, input_dim=input_dim,
                    hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                    use_attention=use_attention, use_dual_output=use_dual_output,
                    arch_type=arch_type,
                    val_slugs=val_slugs, temp_name="_tmp_baseline_val_model.pt",
                )
                true_comp = _true_val_composite(
                    profit_factor=true_metrics["profit_factor"],
                    sharpe=true_metrics["sharpe"],
                    total_return=true_metrics["total_return"],
                    n_trades=true_metrics["n_trades"],
                    max_drawdown=true_metrics["max_drawdown"],
                    min_trades=_true_min_trades,
                    max_drawdown_limit=_true_max_dd,
                )
                print(
                    f"  [true-val] PF={true_metrics['profit_factor']:.2f} "
                    f"Sharpe={true_metrics['sharpe']:.3f} Ret={true_metrics['total_return']*100:.2f}% "
                    f"Trades={true_metrics['n_trades']} DD={true_metrics['max_drawdown']*100:.2f}% "
                    f"Score={true_comp:.3f}"
                )
                if true_comp > best_true_composite:
                    best_true_composite = true_comp
                    save_checkpoint(model_path, model, input_dim,
                                    hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                                    use_attention=use_attention, use_dual_output=use_dual_output,
                                    arch_type=arch_type,
                                    model_contract_version=_contract_version,
                                    feature_columns_hash=_feat_hash,
                                    target_type="resolution")
                    _checkpoint_saved = True
                    print(f"  -> Saved checkpoint (true={true_comp:.3f}, "
                          f"val_hit={val_hit:.3f}, val_PF={val_pf:.2f}, val_loss={val_loss:.4f})")
            else:
                if use_resolution:
                    # Warmup phase: save best val_loss with proper resolution metadata
                    save_checkpoint(model_path, model, input_dim,
                                    hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                                    use_attention=use_attention, use_dual_output=use_dual_output,
                                    arch_type=arch_type,
                                    model_contract_version=_contract_version,
                                    feature_columns_hash=_feat_hash,
                                    target_type="resolution")
                    _best_val_loss_epoch = epoch + 1
                    _checkpoint_saved = True
                    print(f"  -> Saved checkpoint (val_loss={val_loss:.4f}, epoch={epoch+1}, warmup phase)")
                else:
                    save_checkpoint(model_path, model, input_dim,
                                    hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                                    use_attention=use_attention, use_dual_output=use_dual_output,
                                    arch_type=arch_type,
                                    model_contract_version="",
                                    feature_columns_hash="",
                                    target_type="regression")
                    print(f"  -> Saved checkpoint (val_loss={val_loss:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"Early stopping at epoch {epoch+1} "
                      f"({patience} consecutive epochs without val_loss improvement).")
                break

    # ---- Fallback checkpoint (true-val gate never passed) ----
    if use_resolution and best_true_composite == float("-inf"):
        if _checkpoint_saved:
            # Best val_loss checkpoint already saved during warmup — keep it.
            print(f"[INFO] Using best val_loss checkpoint from warmup phase "
                  f"(epoch {_best_val_loss_epoch}; true-val gate never triggered).")
        else:
            # Nothing saved at all — save end-of-training model as last resort.
            print("[WARN] No checkpoint was saved at all (gate never passed). "
                  "Saving end-of-training model as fallback.")
            save_checkpoint(model_path, model, input_dim,
                            hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                            use_attention=use_attention, use_dual_output=use_dual_output,
                            arch_type=arch_type,
                            model_contract_version=_contract_version,
                            feature_columns_hash=_feat_hash,
                            target_type="resolution")

    # ---- Temperature scaling ----
    if use_resolution:
        # Reload best checkpoint for temperature fitting
        from NN_Poly_bot.training.checkpoints import load_checkpoint as _load_ckpt
        best_ckpt = _load_ckpt(model_path)
        model.load_state_dict(best_ckpt.state_dict)
        model.eval()

        temperature = _fit_temperature_scaling(model, val_loader, device)
        _t_json = {"mode": "platt", "a": temperature, "b": 0.0, "temperature": temperature}
        (config.artifacts_root / "temperature.json").write_text(
            json.dumps(_t_json), encoding="utf-8"
        )

    # ---- Test ----
    model.eval()
    correct = total = 0
    test_pred_yes = 0
    all_probs = []
    with torch.no_grad():
        for xb, yb, *_ in test_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    preds = model(xb)
            else:
                preds = model(xb)
            probs = preds.view(-1).sigmoid()
            pred_binary = probs.gt(0.5).float()
            correct += (pred_binary == yb.view(-1)).sum().item()
            test_pred_yes += pred_binary.sum().item()
            total   += yb.numel()
            all_probs.extend(probs.cpu().numpy().tolist())

    if total > 0 and use_resolution:
        all_probs_np = np.array(all_probs, dtype=np.float64)
        print(f"\nTest Resolution Accuracy: {correct/total:.4f}  ({correct}/{total})")
        print("  Healthy range: 0.54-0.65.  Near 1.0 = still leaking!")
        print(f"  Pred YES%: {100*test_pred_yes/total:.1f}%  (should be ~50%)")
        print(
            "  P(YES) stats: "
            f"mean={all_probs_np.mean():.4f}  std={all_probs_np.std():.4f}  "
            f"min={all_probs_np.min():.4f}  max={all_probs_np.max():.4f}"
        )

    return TrainResult(model_path=model_path, input_dim=input_dim, seq_len=SEQ_LEN)


def _fit_ensemble_platt(
    config: Config,
    member_paths: list[Path],
    member_arch_types: list[str],
    records: list,
    feat_cols: list[str],
) -> "dict | None":
    """Fit ensemble-level Platt scaling on the val set's averaged logits.

    Averages raw logits across all ensemble members first, then fits Platt
    scaling on the resulting averaged logits — matching how the backtester
    and paper_trader apply the transform at inference time.

    Returns None if the scaler or val records are unavailable.
    """
    from NN_Poly_bot.training.loss import fit_platt_scaling as _fit_platt
    from NN_Poly_bot.training.checkpoints import load_checkpoint as _lc

    train_cfg = config.raw.get("training", {})
    split_cfg = config.raw.get("data", {}).get(
        "train_val_test_split", {"train_frac": 0.70, "val_frac": 0.15, "test_frac": 0.15}
    )
    SEQ_LEN = int(train_cfg.get("seq_len", 20))
    WINDOW_STRIDE = int(train_cfg.get("window_stride", 1))

    n_markets = len(records)
    n_train_m = int(n_markets * split_cfg["train_frac"])
    n_val_m = int(n_markets * split_cfg["val_frac"])
    val_recs = records[n_train_m : n_train_m + n_val_m]
    if not val_recs:
        print("[ensemble] Platt: no val records — skipping.")
        return None

    scaler_path = config.artifacts_root / "feature_scaler.pkl"
    if not scaler_path.exists():
        print("[ensemble] Platt: feature_scaler.pkl missing — skipping.")
        return None
    scaler = joblib.load(scaler_path)

    scaled_val = [(scaler.transform(r[3]).astype(np.float32), r[1], r[4]) for r in val_recs]
    val_ds = LazyWindowDataset(scaled_val, seq_len=SEQ_LEN, stride=WINDOW_STRIDE)
    if len(val_ds) == 0:
        print("[ensemble] Platt: val dataset is empty — skipping.")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = records[0][3].shape[1]

    models = []
    for path, arch in zip(member_paths, member_arch_types):
        try:
            ckpt = _lc(path)
            m = build_model(arch, input_dim, config)
            m.load_state_dict(ckpt.state_dict)
            m.to(device)
            m.eval()
            models.append(m)
        except Exception as e:
            print(f"[ensemble] Platt: failed to load {path.name}: {e}")
    if not models:
        return None

    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False, num_workers=0, drop_last=False)
    all_avg_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in val_loader:
            xb = batch[0].to(device, non_blocking=True)
            yb = batch[1]
            logits_list = []
            for m in models:
                out = m(xb)
                logit = out[0] if isinstance(out, tuple) else out
                logits_list.append(logit.detach().float())
            avg_l = torch.stack(logits_list).mean(dim=0).view(-1).cpu()
            all_avg_logits.append(avg_l)
            all_labels.append(yb.view(-1))

    avg_logits_t = torch.cat(all_avg_logits)
    labels_t = torch.cat(all_labels)
    print(f"[ensemble] Fitting Platt scaling on {len(avg_logits_t):,} val windows "
          f"({len(val_recs)} markets)...")
    return _fit_platt(avg_logits_t, labels_t)


def train_ensemble(config: Config) -> list[Path]:
    """Train an architecturally-diverse ensemble and write ensemble_manifest.json.

    Reads ``training.ensemble_plan`` (list of {arch, seed} dicts) from config.
    Falls back to the legacy ``n_ensemble_seeds`` (all LSTM) when ensemble_plan
    is absent.

    Each member is saved as ensemble_member_{i}.pt in artifacts_root.
    The primary sequence_model_reg.pt is always member 0.

    Usage:
        python -m NN_Poly_bot.training.train --ensemble
    """
    train_cfg = config.raw.get("training", {})
    plan = train_cfg.get("ensemble_plan", None)
    if plan and isinstance(plan, list):
        ensemble_members = [(str(m["arch"]), int(m["seed"])) for m in plan]
    else:
        n_seeds = int(train_cfg.get("n_ensemble_seeds", 3))
        ensemble_members = [("lstm", 42 + i * 1000) for i in range(n_seeds)]

    n_total = len(ensemble_members)
    member_paths: list[Path] = []
    member_arch_types: list[str] = []
    member_seeds: list[int] = []
    member_temp_json: str | None = None  # temperature.json content from member 0

    # Pre-load training data once for all members (avoids n_total x JSON I/O)
    _needs_training = any(
        not (config.artifacts_root / f"ensemble_member_{i}.pt").exists()
        for i in range(n_total)
    )
    _shared_preloaded = None
    if _needs_training:
        _shared_train_cfg = config.raw.get("training", {})
        _shared_seq_len = int(_shared_train_cfg.get("seq_len", 20))
        _shared_max_frac = float(_shared_train_cfg.get("max_train_time_frac", 0.30))
        print(f"\n[ensemble] Pre-loading shared training data "
              f"(saves ~{n_total - 1}x data loading for {n_total} members)...")
        _shared_records, _shared_feat_cols = _build_time_grid_records(
            config,
            seq_len=_shared_seq_len,
            stage_start_frac=0.0,
            stage_end_frac=_shared_max_frac,
            label_mode="resolution",
            horizon_steps=None,
            price_exclude=_PRICE_EXCLUDE,
            stage_name="ensemble-shared",
        )
        _shared_preloaded = (_shared_records, _shared_feat_cols)

    for i, (arch, seed) in enumerate(ensemble_members):
        dest = config.artifacts_root / f"ensemble_member_{i}.pt"
        if dest.exists():
            print(f"\n{'='*60}")
            print(f" ENSEMBLE MEMBER {i+1}/{n_total}  arch={arch}  seed={seed}  [SKIPPED — file exists]")
            print(f"{'='*60}")
            member_paths.append(dest)
            member_arch_types.append(arch)
            member_seeds.append(seed)
            if i == 0 and member_temp_json is None:
                temp_path = config.artifacts_root / "temperature.json"
                if temp_path.exists():
                    member_temp_json = temp_path.read_text(encoding="utf-8")
            continue
        print(f"\n{'='*60}")
        print(f" ENSEMBLE MEMBER {i+1}/{n_total}  arch={arch}  seed={seed}")
        print(f"{'='*60}")
        result = train_baseline(config, seed=seed, arch_type=arch,
                                preloaded_data=_shared_preloaded)
        shutil.copy2(result.model_path, dest)
        member_paths.append(dest)
        member_arch_types.append(arch)
        member_seeds.append(seed)
        print(f"  Saved member {i}: {dest.name}  (arch={arch}, seed={seed})")
        # Capture member 0's temperature calibration before it gets overwritten.
        if i == 0:
            temp_path = config.artifacts_root / "temperature.json"
            if temp_path.exists():
                member_temp_json = temp_path.read_text(encoding="utf-8")

    # Restore member 0 as the canonical single-model fallback.
    shutil.copy2(member_paths[0], config.artifacts_root / "sequence_model_reg.pt")
    print(f"  Restored sequence_model_reg.pt <- member 0 (arch={member_arch_types[0]}, seed={member_seeds[0]})")
    if member_temp_json is not None:
        (config.artifacts_root / "temperature.json").write_text(member_temp_json, encoding="utf-8")
        print(f"  Restored temperature.json <- member 0")

    # Ensemble-level Platt scaling: average all 7 models' logits on val set,
    # then fit Platt (a, b) — this is the calibration that will actually be used
    # at inference time (matches backtester averaging order).
    if _shared_preloaded is not None:
        print("\n[ensemble] Fitting ensemble-level Platt scaling...")
        try:
            _platt = _fit_ensemble_platt(
                config, member_paths, member_arch_types, *_shared_preloaded
            )
            if _platt is not None:
                (config.artifacts_root / "temperature.json").write_text(
                    json.dumps(_platt), encoding="utf-8"
                )
                print(f"  Saved ensemble Platt: a={_platt['a']:.4f}, b={_platt['b']:.4f}")
            else:
                print("  Ensemble Platt skipped — keeping member 0 temperature.")
        except Exception as _e:
            print(f"  [WARN] Ensemble Platt fitting failed: {_e}. Keeping member 0 temperature.")
    else:
        print("\n[ensemble] Skipping ensemble Platt fitting (all members were pre-existing).")

    # Use relative paths (relative to artifacts_root) for portability, but also
    # store absolute paths as fallback for the existing loading code.
    manifest = {
        "n_members": n_total,
        "arch_types": member_arch_types,
        "seeds": member_seeds,
        "paths": [str(p) for p in member_paths],
    }
    manifest_path = config.artifacts_root / "ensemble_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nEnsemble manifest saved: {manifest_path}")
    print(f"  Members: {list(zip(member_arch_types, member_seeds))}")
    return member_paths


if __name__ == "__main__":
    import argparse
    from NN_Poly_bot.config.env import load_config
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble", action="store_true", help="Train ensemble (N seeds)")
    args = parser.parse_args()
    cfg = load_config()
    if args.ensemble:
        train_ensemble(cfg)
    else:
        train_baseline(cfg)
