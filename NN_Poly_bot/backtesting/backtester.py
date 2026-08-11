from __future__ import annotations

import joblib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json
import hashlib
import time

import numpy as np
import pandas as pd
import torch

from NN_Poly_bot.config.env import Config
from NN_Poly_bot.data.loader import (
    get_complete_market_slugs, load_market_summaries,
)
from NN_Poly_bot.data.preprocess import build_time_grid_for_slug
from NN_Poly_bot.features.feature_engineering import (
    build_feature_matrix, add_time_grid_features,
)
from NN_Poly_bot.models.model_registry import build_model
from NN_Poly_bot.backtesting.stats import PerformanceStats, summarize_performance
from NN_Poly_bot.training.checkpoints import load_checkpoint
from NN_Poly_bot.core.strategy_engine import StrategyParams, decide_trade_action
from NN_Poly_bot.core.risk_engine import compute_dd_kelly, compute_effective_probability, compute_bet_size, scale_kelly_by_conviction, scale_kelly_by_price_zone, compute_market_allowance
from NN_Poly_bot.core.symmetry import resolve_symmetric_trading_params
from NN_Poly_bot.core.execution_model import ExecutionParams, execute_entry_order, settle_market_position


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    summary: PerformanceStats


# ---------------------------------------------------------------------------
# Position sizing helpers (shared with paper trader via import)
# ---------------------------------------------------------------------------

def _compute_bet_size(
    p: float,
    price: float,
    bankroll: float,
    bankroll_at_start: float,
    kelly_fraction: float,
    min_bet_dollars: float = 1.0,
    min_shares: float = 5.0,
    share_rounding: float = 0.1,
    is_maker: bool = False,
    max_position_fraction: float = 0.05,
    min_position_fraction: float = 0.0,
    model_sizing_factor: float = 1.0,
) -> float:
    """Compute bet size with guardrails.

    max_position_fraction: per-trade cap as fraction of bankroll_at_start.
    model_sizing_factor: dual-output sizing multiplier [0.1, 2.0]; default 1.0 (unchanged).
    """
    if price <= 0.0 or price >= 1.0:
        return 0.0
    p = float(max(0.0, min(1.0, p)))
    b = (1.0 - price) / price
    kf = (p * b - (1.0 - p)) / b
    if kf <= 0.0:
        return 0.0

    target = kf * kelly_fraction * model_sizing_factor
    suggest = target * bankroll
    max_invest = max_position_fraction * bankroll_at_start
    min_invest = max(0.0, min_position_fraction * bankroll_at_start)
    invest = min(max(suggest, min_invest), max_invest, bankroll)
    if invest <= 0.0:
        return 0.0

    shares = invest / price
    if share_rounding > 0:
        shares = round(shares / share_rounding) * share_rounding

    cost = shares * price
    if is_maker:
        if shares < min_shares:
            return 0.0
    else:
        if cost < min_bet_dollars:
            return 0.0

    return shares


def _should_allow_hedge(
    avg_yes_price: float,
    avg_no_price: float,
    confidence: float,
    hedge_moderate_threshold: float = 0.70,
    hedge_fractional_allowance: float = 1.5,
) -> tuple[bool, float | None]:
    """Determine whether to allow a hedge trade."""
    if avg_yes_price + avg_no_price < 1.0 and confidence > 0.6:
        return True, None
    if confidence > 0.85:
        return True, None
    if confidence > hedge_moderate_threshold:
        return True, hedge_fractional_allowance
    return False, None



def _select_consecutive_backtest_window(
    *,
    all_slugs: list[str],
    config: Config,
    window_size: int = 500,
    rotate_windows: bool = True,
    quiet: bool = False,
) -> tuple[list[str], int]:
    """
    Select one consecutive window of markets and persist a rolling cursor.

    Policy: each run advances to the next consecutive window to reduce tuning
    overfit from repeatedly evaluating on the same static subset.
    """
    n_total = len(all_slugs)
    if n_total == 0:
        return [], 0
    if n_total <= window_size:
        return list(all_slugs), 0

    state_path = config.artifacts_root / "backtest_window_state.json"
    max_start = n_total - window_size
    start_idx = 0
    if rotate_windows and state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            start_idx = int(state.get("next_start_index", 0))
        except Exception:
            start_idx = 0
    start_idx = max(0, min(start_idx, max_start))
    selected = list(all_slugs[start_idx : start_idx + window_size])

    if rotate_windows:
        next_start = start_idx + window_size
        if next_start > max_start:
            next_start = 0
        state = {
            "window_size": int(window_size),
            "n_total": int(n_total),
            "last_start_index": int(start_idx),
            "next_start_index": int(next_start),
            "updated_at_unix": float(time.time()),
        }
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except Exception as exc:
            if not quiet:
                print(f"  [WARN] Failed to persist backtest window state: {exc}")

    return selected, start_idx



def run_backtest(
    config: Config,
    allowed_slugs: "list[str] | None" = None,
    model_path_override: "Path | None" = None,
    temperature_override: "float | None" = None,
    quiet: bool = False,
) -> BacktestResult:
    """
    Run backtest using single-model time-grid inference.

    Each market is loaded independently via build_time_grid_for_slug() + add_time_grid_features().
    Markets are selected as a consecutive rotating window (backtest_window_size from config).
    All trade filters (consensus-alignment, Kelly, hedge, DD guard) are applied identically to
    the paper trader for full parity.
    """
    def _p(msg: str = "") -> None:
        if not quiet:
            print(msg)

    _p("Running single-model time-grid backtest...")
    t0 = time.time()

    # ------------------------------------------------------------------ #
    # 1. Load model artifacts (scaler, model, ensemble, temperature)       #
    # ------------------------------------------------------------------ #
    target_type = "regression"
    target_path = config.artifacts_root / "target_type.json"
    if target_path.exists():
        try:
            target_type = json.loads(target_path.read_text(encoding="utf-8")).get("target", "regression")
        except Exception:
            pass
    config.raw["target_type"] = target_type

    feature_cols_path = config.artifacts_root / "feature_columns.json"
    saved_columns: list[str] = []
    if feature_cols_path.exists():
        try:
            saved_columns = json.loads(feature_cols_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    scaler_path = config.artifacts_root / "feature_scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run train.py first.")
    scaler = joblib.load(scaler_path)

    model_path = model_path_override or (config.artifacts_root / "sequence_model_reg.pt")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run train.py first.")
    checkpoint = load_checkpoint(model_path)
    contract_cfg = str(config.raw.get("model", {}).get("contract_version", "")).strip()
    if contract_cfg and checkpoint.model_contract_version and checkpoint.model_contract_version != contract_cfg:
        raise RuntimeError(
            f"Model contract mismatch: checkpoint={checkpoint.model_contract_version} config={contract_cfg}"
        )
    if saved_columns and checkpoint.feature_columns_hash:
        cols_payload = json.dumps(list(saved_columns), separators=(",", ":"), ensure_ascii=True)
        cols_hash = hashlib.sha256(cols_payload.encode("utf-8")).hexdigest()
        if checkpoint.feature_columns_hash != cols_hash:
            pretrain_cols_path = config.artifacts_root / "feature_columns_pretrain.json"
            fallback_cols: list[str] | None = None
            if pretrain_cols_path.exists():
                try:
                    pretrain_cols = json.loads(pretrain_cols_path.read_text(encoding="utf-8"))
                    pre_payload = json.dumps(list(pretrain_cols), separators=(",", ":"), ensure_ascii=True)
                    pre_hash = hashlib.sha256(pre_payload.encode("utf-8")).hexdigest()
                    if pre_hash == checkpoint.feature_columns_hash:
                        fallback_cols = list(pretrain_cols)
                except Exception:
                    fallback_cols = None
            if fallback_cols is not None:
                _p(
                    "  [WARN] feature_columns.json hash mismatch; "
                    "using feature_columns_pretrain.json to match checkpoint."
                )
                saved_columns = fallback_cols
            else:
                raise RuntimeError(
                    "Feature column hash mismatch. Retrain model or regenerate feature_columns.json "
                    "from the same training run as sequence_model_reg.pt."
                )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _p(f"  Device: {device} | "
       f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    _p(f"  Model: input_dim={checkpoint.input_dim}, hidden_dim={checkpoint.hidden_dim}, "
       f"num_layers={checkpoint.num_layers}")

    # Handle feature dimension mismatch between checkpoint and feature_columns.json.
    if saved_columns and len(saved_columns) != checkpoint.input_dim:
        _p(f"  [WARN] Feature mismatch: saved_columns has {len(saved_columns)}, "
           f"model expects {checkpoint.input_dim}")
        # Try loading pretrain feature columns as a fallback contract.
        pretrain_cols_path = config.artifacts_root / "feature_columns_pretrain.json"
        if pretrain_cols_path.exists():
            try:
                pretrain_columns = json.loads(pretrain_cols_path.read_text(encoding="utf-8"))
                if len(pretrain_columns) == checkpoint.input_dim:
                    _p(f"  Using pretrain feature columns ({len(pretrain_columns)} features)")
                    saved_columns = pretrain_columns
                else:
                    _p(f"  Truncating feature columns to {checkpoint.input_dim}")
                    saved_columns = saved_columns[:checkpoint.input_dim]
            except Exception as e:
                _p(f"  Truncating feature columns to {checkpoint.input_dim}")
                saved_columns = saved_columns[:checkpoint.input_dim]
        else:
            _p(f"  Truncating feature columns to {checkpoint.input_dim}")
            saved_columns = saved_columns[:checkpoint.input_dim]

    backtest_cfg = config.raw.get("backtest", {})
    model = build_model(
        arch_type=getattr(checkpoint, "arch_type", "lstm"),
        input_dim=checkpoint.input_dim,
        config=config,
        hidden_dim=checkpoint.hidden_dim,
        num_layers=checkpoint.num_layers,
        dropout=checkpoint.dropout,
        use_attention=getattr(checkpoint, "use_attention", False),
        use_dual_output=getattr(checkpoint, "use_dual_output", False),
    ).to(device)
    model.load_state_dict(checkpoint.state_dict, strict=False)
    model.eval()

    models = [model]
    _manifest_path = config.artifacts_root / "ensemble_manifest.json"
    if bool(backtest_cfg.get("use_ensemble", False)) and _manifest_path.exists():
        try:
            _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
            _arch_types = _manifest.get("arch_types", [])
            _ens_models = []
            for _i, _path_str in enumerate(_manifest.get("paths", [])):
                _p_path = Path(_path_str)
                if _p_path.exists():
                    _ckpt = load_checkpoint(_p_path)
                    _arch = _arch_types[_i] if _i < len(_arch_types) else getattr(_ckpt, "arch_type", "lstm")
                    _m = build_model(
                        arch_type=_arch,
                        input_dim=_ckpt.input_dim,
                        config=config,
                        hidden_dim=_ckpt.hidden_dim,
                        num_layers=_ckpt.num_layers,
                        dropout=_ckpt.dropout,
                        use_attention=getattr(_ckpt, "use_attention", False),
                        use_dual_output=getattr(_ckpt, "use_dual_output", False),
                    ).to(device)
                    _m.load_state_dict(_ckpt.state_dict, strict=False)
                    _m.eval()
                    _ens_models.append(_m)
            if _ens_models:
                models = _ens_models  # replace primary with ensemble members
                _p(f"  Ensemble: {len(models)} members loaded")
            else:
                _p("  [WARN] Ensemble manifest has no valid members. Using single model.")
        except Exception as _e:
            _p(f"  [WARN] Ensemble loading failed: {_e}. Using single model.")
    elif bool(backtest_cfg.get("use_ensemble", False)):
        _p("  [WARN] use_ensemble=true but ensemble_manifest.json not found. "
           "Run: python -m NN_Poly_bot.training.train --ensemble")
    else:
        _p(f"  Ensemble: disabled (single model)")

    # Load Platt scaling params (backward compat with old {"temperature": T} format).
    if temperature_override is not None:
        platt_a = float(temperature_override)
        platt_b = 0.0
    else:
        platt_a = 1.0
        platt_b = 0.0
        temp_path = config.artifacts_root / "temperature.json"
        if temp_path.exists():
            try:
                _td = json.loads(temp_path.read_text(encoding="utf-8"))
                if _td.get("mode") == "platt":
                    platt_a = float(_td.get("a", 1.0))
                    platt_b = float(_td.get("b", 0.0))
                else:
                    platt_a = float(_td.get("temperature", 1.0))
                platt_a = max(1.0, platt_a)  # never sharpen
                _p(f"  Platt scaling: a={platt_a:.4f}, b={platt_b:.4f}")
            except Exception:
                pass
    temperature = platt_a  # keep for any downstream references

    # Optional meta-learner (XGBoost stacking layer)
    meta_learner = None
    meta_feature_cols = None
    if bool(backtest_cfg.get("use_meta_learner", False)):
        _ml_path = config.artifacts_root / "meta_learner.pkl"
        _mf_path = config.artifacts_root / "meta_learner_features.json"
        if _ml_path.exists() and _mf_path.exists():
            try:
                meta_learner = joblib.load(_ml_path)
                meta_feature_cols = json.loads(_mf_path.read_text(encoding="utf-8"))
                _p(f"  Meta-learner: loaded ({len(meta_feature_cols)} features)")
            except Exception as _me:
                _p(f"  [WARN] Meta-learner load failed: {_me}")
        else:
            _p("  [WARN] use_meta_learner=true but meta_learner.pkl not found. "
               "Run: python -m NN_Poly_bot.training.train_meta_learner")

    snr_threshold = float(backtest_cfg.get("snr_abstention_threshold", 0.0))

    # Optional Binance 5m bundles (loaded once, kept on GPU for per-market batch inference)
    _b5m_cfg = config.raw.get("binance_5m", {})
    binance_5m_bundle = None
    model_b_5m_bundle = None
    if bool(_b5m_cfg.get("enabled", False)):
        try:
            from NN_Poly_bot.binance_5m.inference_5m import load_model_a_5m_bundle
            from NN_Poly_bot.binance_5m.model_b_5m import load_model_b_5m
            _b5m_artifacts = config.artifacts_root / "binance_5m"
            binance_5m_bundle = load_model_a_5m_bundle(artifacts_dir=_b5m_artifacts, device=device)
            if bool(_b5m_cfg.get("model_b", {}).get("enabled", False)):
                model_b_5m_bundle = load_model_b_5m(_b5m_artifacts)
            _p(f"  Binance 5m system: Model A loaded | "
               f"Model B: {'loaded' if (model_b_5m_bundle and model_b_5m_bundle.is_trained) else 'disabled'}")
        except Exception as _e5:
            _p(f"  [WARN] Binance 5m load failed: {_e5}. Using Poly-only signal.")
            binance_5m_bundle = None
            model_b_5m_bundle = None

    SEQ_LEN = int(config.raw.get("training", {}).get("seq_len", 12))

    # ------------------------------------------------------------------ #
    # 2. Determine which markets to backtest                               #
    # ------------------------------------------------------------------ #
    data_cfg = config.raw.get("data", {})
    train_cfg = config.raw.get("training", {})
    require_all_data = bool(backtest_cfg.get("require_all_data", data_cfg.get("require_all_data", False)))
    only_test = bool(backtest_cfg.get("only_test_markets", False))
    grid_ms = int(train_cfg.get("time_grid_seconds", 5)) * 1000
    n_steps_total = 60
    max_time_frac = float(backtest_cfg.get("max_eval_tick_fraction", train_cfg.get("max_train_time_frac", 0.30)))
    max_eval_step = max(SEQ_LEN, int(n_steps_total * max_time_frac))  # e.g. 18
    _grid_step_sec = int(train_cfg.get("time_grid_seconds", 5))
    _cooldown_secs = float(config.raw.get("live", {}).get("trade_cooldown_seconds", 0.0))
    cooldown_steps = int(_cooldown_secs / max(_grid_step_sec, 1)) if _cooldown_secs > 0 else 0

    _diag_skipped_scaler    = 0
    _diag_skipped_zone      = 0
    _diag_skipped_entropy   = 0
    _diag_skipped_consec    = 0
    _diag_skipped_edge      = 0
    _diag_skipped_bet       = 0
    _diag_skipped_load      = 0
    _diag_skipped_breakeven = 0
    _diag_divergences: list[float] = []

    if require_all_data:
        # Time-grid parity set: poly ticks + poly OB + BTC ticks
        all_complete_slugs = get_complete_market_slugs(config)
        _p(f"  Complete markets (poly+ob+btc): {len(all_complete_slugs)}")

        if allowed_slugs is not None:
            allowed_set = set(allowed_slugs)
            all_complete_slugs = [s for s in all_complete_slugs if s in allowed_set]
            _p(f"  Restricted to explicit slug set: {len(all_complete_slugs)}")

        if only_test and allowed_slugs is None:
            split_path = config.artifacts_root / "market_split.json"
            if split_path.exists():
                try:
                    split_data = json.loads(split_path.read_text(encoding="utf-8"))
                    test_slugs_list = split_data.get("test_slugs") or []
                    if test_slugs_list:
                        test_set = set(test_slugs_list)
                        all_complete_slugs = [s for s in all_complete_slugs if s in test_set]
                        _p(f"  Restricted to {len(all_complete_slugs)} test market slugs")
                except Exception:
                    pass

        if allowed_slugs is not None:
            all_slugs = list(all_complete_slugs)
            _p(f"  Backtest markets: {len(all_slugs)} (explicit slug set)")
        else:
            window_size = int(backtest_cfg.get("backtest_window_size", 500))
            rotate_windows = bool(backtest_cfg.get("rotate_backtest_windows", True))
            all_slugs, start_idx = _select_consecutive_backtest_window(
                all_slugs=all_complete_slugs,
                config=config,
                window_size=window_size,
                rotate_windows=rotate_windows,
                quiet=quiet,
            )
            _p(
                f"  Backtest markets: {len(all_slugs)} "
                f"(consecutive window size={window_size}, start={start_idx}, rotate={rotate_windows})"
            )
    # Load Chainlink Price-to-Beat data (optional; falls back to Binance if missing)
    from NN_Poly_bot.data.loader import load_chainlink_prices
    _chainlink_prices = load_chainlink_prices(config)
    if _chainlink_prices:
        _p(f"  Chainlink PTB: {len(_chainlink_prices)} market entries loaded")

    # Resolution lookup
    summaries = load_market_summaries(config)
    slug_to_winner: dict[str, float] = {}
    _res_threshold = float(data_cfg.get("resolution_last_tick_threshold", 0.9))
    for s in summaries:
        if isinstance(s, dict) and "slug" in s and "winner" in s:
            w = str(s["winner"]).strip().lower()
            slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0

    # ------------------------------------------------------------------ #
    # 3. Config parameters (strict symmetric tuning)                      #
    # ------------------------------------------------------------------ #
    bankroll        = float(backtest_cfg.get("starting_balance", 100.0))
    kelly_fraction  = float(backtest_cfg.get("kelly_fraction", 0.20))
    max_trades_mkt  = int(backtest_cfg.get("max_trades_per_market", 1))
    enforce_zone    = bool(backtest_cfg.get("enforce_price_zone", True))
    order_type      = str(backtest_cfg.get("order_type", "taker")).strip().lower()
    is_maker        = order_type in ("maker", "limit", "post_only")
    sym = resolve_symmetric_trading_params(config, strict=True)
    edge_threshold = sym.edge_threshold
    long_edge_threshold = sym.long_edge_threshold
    short_edge_threshold = sym.short_edge_threshold
    enforce_symmetric_tuning = True
    consensus_margin = sym.consensus_margin
    allow_long = bool(backtest_cfg.get("allow_long", True))
    allow_short = bool(backtest_cfg.get("allow_short", True))
    max_pos_frac    = float(backtest_cfg.get("max_position_fraction", 0.07))
    # Per-trade cap: default equals full per-market cap (no splitting across trades).
    _default_per_trade = max_pos_frac
    per_trade_pos_frac = float(backtest_cfg.get("per_trade_position_fraction", _default_per_trade))
    min_trade_pos_frac = float(backtest_cfg.get("min_trade_position_fraction", 0.0))
    sym_zone_min    = float(backtest_cfg.get("symmetric_zone_min", 0.25))
    sym_zone_max    = float(backtest_cfg.get("symmetric_zone_max", 0.75))
    min_bet_dollars = float(backtest_cfg.get("min_bet_dollars", 1.0))
    min_shares      = float(backtest_cfg.get("min_shares", 5.0))
    share_rounding  = float(backtest_cfg.get("share_rounding", 0.1))
    hedge_moderate  = float(backtest_cfg.get("hedge_moderate_threshold", 0.70))
    hedge_frac_allow = float(backtest_cfg.get("hedge_fractional_allowance", 1.5))
    bs              = int(backtest_cfg.get("inference_batch_size", 2048))
    use_adaptive_kelly = bool(backtest_cfg.get("adaptive_kelly", True))
    kelly_p_cap        = float(backtest_cfg.get("kelly_p_cap", 0.99))
    use_dd_guard        = bool(backtest_cfg.get("use_drawdown_guard", True))
    dd_reduce_threshold = float(backtest_cfg.get("dd_reduce_threshold", 0.15))
    dd_hard_threshold   = float(backtest_cfg.get("dd_hard_threshold",   0.25))
    entropy_threshold      = sym.entropy_threshold
    long_entropy_threshold = sym.long_entropy_threshold
    long_yes_min           = sym.long_yes_min
    short_yes_max          = sym.short_yes_max
    max_divergence      = float(backtest_cfg.get("max_divergence_threshold", float("inf")))
    consec_required     = int(backtest_cfg.get("consecutive_signals_required", 3))
    use_regime_filter    = bool(backtest_cfg.get("use_regime_filter", False))
    regime_window        = int(backtest_cfg.get("regime_window", 20))
    regime_min_obs       = int(backtest_cfg.get("regime_min_obs", 5))
    regime_yes_threshold = float(backtest_cfg.get("regime_yes_threshold", 0.60))
    regime_no_threshold  = float(backtest_cfg.get("regime_no_threshold",  0.40))
    exec_cfg = backtest_cfg.get("execution_model", {})
    # Read taker_offset from live config — this is a real execution cost
    live_cfg = config.raw.get("live", {})
    _taker_offset = float(live_cfg.get("taker_offset", 0.0)) if not is_maker else 0.0
    execution_params = ExecutionParams(
        mode=str(exec_cfg.get("mode", "realistic")),
        latency_ms_mean=float(exec_cfg.get("latency_ms_mean", 120.0)),
        latency_ms_std=float(exec_cfg.get("latency_ms_std", 40.0)),
        partial_fill_enabled=bool(exec_cfg.get("partial_fill_enabled", True)),
        partial_fill_min_ratio=float(exec_cfg.get("partial_fill_min_ratio", 0.65)),
        slippage_bps_mean=float(exec_cfg.get("slippage_bps_mean", 1.5)),
        slippage_bps_std=float(exec_cfg.get("slippage_bps_std", 1.0)),
        max_slippage_bps=float(exec_cfg.get("max_slippage_bps", 8.0)),
        taker_offset=_taker_offset,
        seed=int(exec_cfg.get("seed", 42)),
    )
    use_conviction_scaling  = bool(backtest_cfg.get("use_conviction_scaling", False))
    conviction_min_scale    = float(backtest_cfg.get("conviction_min_scale", 0.5))
    conviction_max_scale    = float(backtest_cfg.get("conviction_max_scale", 1.2))
    breakeven_margin        = float(backtest_cfg.get("breakeven_margin", 0.0))

    strategy_params = StrategyParams(
        target_type=target_type,
        is_maker=is_maker,
        enforce_zone=enforce_zone,
        sym_zone_min=sym_zone_min,
        sym_zone_max=sym_zone_max,
        edge_threshold=edge_threshold,
        long_edge_threshold=long_edge_threshold,
        short_edge_threshold=short_edge_threshold,
        allow_long=allow_long,
        allow_short=allow_short,
        max_divergence=max_divergence,
        entropy_threshold=entropy_threshold,
        long_entropy_threshold=long_entropy_threshold,
        long_yes_min=long_yes_min,
        short_yes_max=short_yes_max,
        consec_required=consec_required,
        use_regime_filter=use_regime_filter,
        regime_yes_threshold=regime_yes_threshold,
        regime_no_threshold=regime_no_threshold,
        snr_threshold=snr_threshold,
        breakeven_margin=breakeven_margin,
        taker_offset=_taker_offset,
    )

    _starting_balance_for_log = float(backtest_cfg.get("starting_balance", 100.0))
    _log_allowance = compute_market_allowance(_starting_balance_for_log, max_pos_frac)
    _p(f"  Config: edge={edge_threshold} (L={long_edge_threshold},S={short_edge_threshold}) | "
       f"max_div={max_divergence} | kelly={kelly_fraction} | "
       f"allowance @ ${_starting_balance_for_log:.0f}: "
       f"${_log_allowance:.2f}/mkt  ${_log_allowance/max(max_trades_mkt,1):.2f}/trade | zone=[{sym_zone_min},{sym_zone_max}]")
    if min_trade_pos_frac > 0:
        _p(f"  Size floor: min_trade_position_fraction={min_trade_pos_frac:.3f}")
    _p(f"  Directional toggles: allow_long={allow_long} | allow_short={allow_short}")
    if enforce_symmetric_tuning:
        _p(f"  Symmetry: edge(L/S)={edge_threshold:.3f} | consensus_margin={consensus_margin:.3f}")
    _p(f"  Consensus filters: long_yes_min={long_yes_min} | short_yes_max={short_yes_max}")
    _p(f"  Filters: entropy<{entropy_threshold} (long<{long_entropy_threshold}) | "
       f"consec={consec_required} | max_trades/mkt={max_trades_mkt}")
    _p(f"  Risk: adaptive_kelly={use_adaptive_kelly} | dd_guard={use_dd_guard} "
       f"(reduce@{dd_reduce_threshold:.0%} hard@{dd_hard_threshold:.0%})")
    _p(f"  Time-grid: seq_len={SEQ_LEN} | max_eval_step={max_eval_step}/{n_steps_total} "
       f"({max_time_frac*100:.0f}%) | cooldown={cooldown_steps} steps ({_cooldown_secs:.0f}s)")

    trades: list[dict] = []
    equity_points: list[float] = [bankroll]
    peak_bankroll = bankroll
    n_long_trades = 0
    n_short_trades = 0
    _diag_skipped_regime = 0
    recent_resolutions: deque[float] = deque(maxlen=regime_window)

    _p(f"\nRunning market-by-market backtest ({len(all_slugs)} markets)...")

    # ------------------------------------------------------------------ #
    # 4. Process each market independently                                 #
    # ------------------------------------------------------------------ #
    n_processed = 0
    for market_idx, slug in enumerate(all_slugs):

        # ---- Load market data (time-grid or legacy) ----
        if require_all_data:
            # Tri-modal: load 60-step time-grid
            _cl_data = _chainlink_prices.get(slug, {})
            _ptb = _cl_data.get("price_to_beat") if isinstance(_cl_data, dict) else None
            grid = build_time_grid_for_slug(slug, config, grid_ms=grid_ms, n_steps=n_steps_total,
                                            price_to_beat=_ptb)
            if grid is None:
                _diag_skipped_load += 1
                continue
            grid = add_time_grid_features(grid, slug=slug)

            # Get resolution label
            if slug in slug_to_winner:
                resolution = slug_to_winner[slug]
            else:
                last_vwap = float(grid["poly_vwap"].iloc[-1]) if "poly_vwap" in grid.columns else 0.5
                if last_vwap >= _res_threshold:
                    resolution = 1.0
                elif last_vwap <= (1.0 - _res_threshold):
                    resolution = 0.0
                else:
                    _diag_skipped_load += 1
                    continue

            # Build feature matrix from grid
            if saved_columns:
                for col in saved_columns:
                    if col not in grid.columns:
                        grid[col] = 0.0
                feature_columns = saved_columns
            else:
                feature_columns = None
            X_raw, _ = build_feature_matrix(grid, feature_columns=feature_columns, label_column=None)
            if X_raw.shape[0] == 0:
                _diag_skipped_load += 1
                continue
            X_raw = np.where(np.isfinite(X_raw), X_raw, 0.0).astype(np.float32)

            scaler_expects = getattr(scaler, "n_features_in_", X_raw.shape[1])
            if X_raw.shape[1] != scaler_expects:
                _diag_skipped_scaler += 1
                if _diag_skipped_scaler <= 3:
                    _p(f"\n  [WARN] Feature mismatch: got {X_raw.shape[1]}, "
                       f"scaler expects {scaler_expects} -- skipping {slug}")
                continue
            X_scaled = scaler.transform(X_raw).astype(np.float32)

            # Price array for trade decisions: use poly_vwap column from grid
            prices_array = (
                grid["poly_vwap"].to_numpy(dtype=np.float64)
                if "poly_vwap" in grid.columns
                else np.full(len(grid), 0.5)
            )
            time_frac_array = (
                grid["time_elapsed_frac"].to_numpy(dtype=np.float64)
                if "time_elapsed_frac" in grid.columns
                else np.linspace(0, 1, len(grid))
            )
            n_ticks = X_scaled.shape[0]  # = n_steps_total = 60
            last_valid = min(max_eval_step, n_ticks) - 1
            if last_valid < SEQ_LEN - 1:
                _diag_skipped_load += 1
                continue
            valid_ends = np.arange(SEQ_LEN - 1, last_valid + 1, dtype=np.int64)

        # ---- Batched inference (ensemble-aware) ----
        n_valid = len(valid_ends)
        preds_at_ends     = np.full(n_valid, np.nan, dtype=np.float32)
        sizings_at_ends   = np.full(n_valid, 1.0,    dtype=np.float32)
        snr_at_ends       = np.full(n_valid, float("inf"), dtype=np.float64)
        n_models_loaded   = len(models)
        # Per-model logits for meta-learner (shape: [n_valid, n_models])
        if meta_learner is not None:
            per_model_logits_at_ends = np.full((n_valid, n_models_loaded), np.nan, dtype=np.float32)
        else:
            per_model_logits_at_ends = None

        class _SeqDS(torch.utils.data.Dataset):
            def __init__(self, X, ends, sl):
                self.X = X; self.ends = ends; self.sl = sl
            def __len__(self): return int(self.ends.shape[0])
            def __getitem__(self, i):
                e = int(self.ends[i])
                return torch.as_tensor(self.X[e - self.sl + 1 : e + 1], dtype=torch.float32), torch.tensor(0.0)

        loader = torch.utils.data.DataLoader(
            _SeqDS(X_scaled, valid_ends, SEQ_LEN),
            batch_size=bs, shuffle=False, pin_memory=True, num_workers=0,
        )

        write_pos = 0
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(device, non_blocking=True)
                batch_logits = []
                batch_sf = None
                for m in models:
                    # Always run in fp32 — evolved/mutated models can overflow float16
                    out = m(xb)
                    if isinstance(out, tuple):
                        logit, sf = out
                        if batch_sf is None:
                            sf_vec = sf.detach().float().squeeze().cpu().view(-1).numpy()
                            batch_sf = sf_vec
                    else:
                        logit = out
                    batch_logits.append(logit.detach().float())
                # Stack per-model logits: [n_models, batch_size, 1]
                stacked = torch.stack(batch_logits)  # [n_models, batch, 1]
                # Average logits across models, then apply single Platt transform.
                # Order: avg THEN transform (not per-model sigmoid then average).
                avg_logit = stacked.mean(dim=0)
                if batch_sf is not None:
                    sizings_at_ends[write_pos : write_pos + batch_sf.shape[0]] = batch_sf
                scaled_logits = avg_logit / platt_a + platt_b
                probs = torch.sigmoid(scaled_logits).cpu().clamp(1e-7, 1.0 - 1e-7)
                logits_out = torch.log(probs / (1.0 - probs))
                flat = logits_out.view(-1).numpy()
                preds_at_ends[write_pos : write_pos + flat.shape[0]] = flat
                # Compute per-window SNR from raw logits
                bs_actual = flat.shape[0]
                if n_models_loaded > 1:
                    raw_stacked = stacked.cpu().numpy().reshape(n_models_loaded, bs_actual)  # [n_models, bs]
                    means = np.abs(raw_stacked.mean(axis=0))
                    stds  = raw_stacked.std(axis=0)
                    snr_at_ends[write_pos : write_pos + bs_actual] = means / (stds + 1e-6)
                if per_model_logits_at_ends is not None:
                    raw_pm = stacked.cpu().numpy().reshape(n_models_loaded, bs_actual).T  # [bs, n_models]
                    per_model_logits_at_ends[write_pos : write_pos + bs_actual, :] = raw_pm
                write_pos += bs_actual

        # ---- Optional Binance 5m override ----
        if binance_5m_bundle is not None:
            try:
                from NN_Poly_bot.binance_5m.data_loader_5m import GRID_MS, N_STEPS
                from NN_Poly_bot.binance_5m.feature_eng_5m import build_feature_grid_5m
                from NN_Poly_bot.binance_5m.inference_5m import infer_batch_5m
                from NN_Poly_bot.binance_5m.inference_5m import SEQ_LEN as SEQ_LEN_5M
                _btick_path = config.binance_ticks_dir / f"{slug}.json"
                if _btick_path.exists():
                    with _btick_path.open(encoding="utf-8") as _f5:
                        _btick_data = json.load(_f5)
                    _bticks = _btick_data.get("ticks", [])
                    _b5m_grid = build_feature_grid_5m(_bticks, n_steps=N_STEPS, grid_ms=GRID_MS)
                    if binance_5m_bundle.scaler is not None:
                        _flat = _b5m_grid.reshape(-1, _b5m_grid.shape[-1])
                        _flat = binance_5m_bundle.scaler.transform(_flat).astype(np.float32)
                        _b5m_grid = _flat.reshape(N_STEPS, -1)

                    _b5m_wins = []
                    _b5m_valid = []
                    for _ve in valid_ends:
                        _b_end = int(_ve) * 5  # Poly 5s step -> Binance 1s step
                        _b_start = _b_end - SEQ_LEN_5M + 1
                        if _b_start < 0 or _b_end >= N_STEPS:
                            _b5m_wins.append(np.zeros((SEQ_LEN_5M, _b5m_grid.shape[-1]), dtype=np.float32))
                            _b5m_valid.append(False)
                        else:
                            _b5m_wins.append(_b5m_grid[_b_start : _b_end + 1].copy())
                            _b5m_valid.append(True)

                    _b5m_wins_arr = np.stack(_b5m_wins)
                    _b5m_probs, _b5m_logits, _b5m_embs = infer_batch_5m(binance_5m_bundle, _b5m_wins_arr)

                    if model_b_5m_bundle is not None and model_b_5m_bundle.is_trained:
                        from NN_Poly_bot.binance_5m.model_b_5m import (
                            build_model_b_5m_input, infer_model_b_5m, extract_poly_5m_ob_features,
                        )
                        _ob_records: list[dict] = []
                        _ob_path = config.order_books_dir / f"{slug}_OB.json"
                        if _ob_path.exists():
                            try:
                                with _ob_path.open(encoding="utf-8") as _fo:
                                    _ob_records = json.load(_fo)
                            except Exception:
                                pass

                    for _i, (_is_valid, _ve) in enumerate(zip(_b5m_valid, valid_ends)):
                        if not _is_valid or np.isnan(preds_at_ends[_i]):
                            continue
                        _logit_val = float(preds_at_ends[_i])
                        _poly_prob = float(1.0 / (1.0 + np.exp(-_logit_val)))
                        _b5m_prob  = float(_b5m_probs[_i])

                        if model_b_5m_bundle is not None and model_b_5m_bundle.is_trained:
                            _ob_feats = extract_poly_5m_ob_features(_ob_records, int(_ve))
                            _snr_i = float(snr_at_ends[_i]) if np.isfinite(snr_at_ends[_i]) else 0.0
                            _ent_i = float(
                                -(_poly_prob * np.log(max(_poly_prob, 1e-9))
                                  + (1 - _poly_prob) * np.log(max(1 - _poly_prob, 1e-9)))
                            )
                            _b5m_pred_dict = {
                                "avg_logit": float(_b5m_logits[_i]),
                                "pred_yes":  _b5m_prob,
                                "variance":  0.0,
                                "snr":       0.0,
                            }
                            _poly_pred_dict = {
                                "pred_yes":  _poly_prob,
                                "avg_logit": _logit_val,
                                "variance":  0.0,
                                "snr":       _snr_i,
                                "entropy":   _ent_i,
                            }
                            _xb = build_model_b_5m_input(_b5m_embs[_i], _b5m_pred_dict, _poly_pred_dict, _ob_feats)
                            _final = infer_model_b_5m(model_b_5m_bundle, _xb)
                            if _final is not None:
                                _fc = float(np.clip(_final, 1e-7, 1.0 - 1e-7))
                                preds_at_ends[_i] = float(np.log(_fc / (1.0 - _fc)))
                        else:
                            _blended = float(np.clip(0.5 * _poly_prob + 0.5 * _b5m_prob, 1e-7, 1.0 - 1e-7))
                            preds_at_ends[_i] = float(np.log(_blended / (1.0 - _blended)))
            except Exception:
                pass  # Fall back to Poly-only signal on any error

        # ---- Simulate trades for this market ----
        bankroll_at_start = bankroll
        # Simple fraction allowance: max_pos_frac * bankroll = max_trades * per_trade_frac * bankroll
        _market_allowance   = compute_market_allowance(bankroll_at_start, max_pos_frac)
        _per_trade_cap_dyn  = _market_allowance / max(max_trades_mkt, 1)
        _per_trade_frac_dyn = _per_trade_cap_dyn / max(bankroll_at_start, 1e-9)

        dd_kelly = compute_dd_kelly(
            kelly_fraction=kelly_fraction,
            use_drawdown_guard=use_dd_guard,
            peak_bankroll=peak_bankroll,
            bankroll=bankroll,
            dd_reduce_threshold=dd_reduce_threshold,
            dd_hard_threshold=dd_hard_threshold,
        )

        pos = {"yes_shares": 0.0, "no_shares": 0.0,
               "invested_yes": 0.0, "invested_no": 0.0,
               "fees": 0.0, "trade_count": 0,
               "entry_price": None, "entry_pred": None,
               "entry_divergence": None, "entry_time_frac": None,
               "last_trade_tick": None}

        signal_streak = {"direction": None, "count": 0}

        for pred_idx, tick_idx in enumerate(valid_ends):
            logit_val = preds_at_ends[pred_idx]
            if np.isnan(logit_val):
                continue

            model_sizing_factor = float(sizings_at_ends[pred_idx])
            window_snr = float(snr_at_ends[pred_idx])

            # Meta-learner override: if enabled, replace pred_value with meta prediction
            if meta_learner is not None and per_model_logits_at_ends is not None:
                raw_logits_row = per_model_logits_at_ends[pred_idx]
                variance_val = float(np.var(raw_logits_row)) if n_models_loaded > 1 else 0.0
                time_frac_val = float(time_frac_array[tick_idx]) if tick_idx < len(time_frac_array) else 0.0
                current_price_for_meta = float(prices_array[tick_idx])
                _price_30_ago = float(prices_array[max(0, tick_idx - 30)])
                btc_return_30_val = current_price_for_meta - _price_30_ago
                consensus_margin_val = 2.0 * abs(current_price_for_meta - 0.5)
                meta_input = np.array(
                    list(raw_logits_row) + [current_price_for_meta, variance_val, window_snr,
                                            time_frac_val, btc_return_30_val, consensus_margin_val],
                    dtype=np.float32,
                ).reshape(1, -1)
                try:
                    meta_prob = float(meta_learner.predict_proba(meta_input)[0, 1])
                except Exception:
                    meta_prob = float(1.0 / (1.0 + np.exp(-float(logit_val))))
                pred_value = meta_prob
            elif target_type == "resolution":
                pred_value = float(1.0 / (1.0 + np.exp(-float(logit_val))))
            else:
                pred_value = float(logit_val)

            current_price = float(prices_array[tick_idx])
            _diag_divergences.append(abs(current_price - pred_value))
            regime_yes_rate = None
            if use_regime_filter and len(recent_resolutions) >= regime_min_obs:
                regime_yes_rate = float(sum(recent_resolutions) / len(recent_resolutions))

            dres = decide_trade_action(
                pred_value=pred_value,
                current_price=current_price,
                config=config,
                params=strategy_params,
                streak_direction=signal_streak["direction"],
                streak_count=signal_streak["count"],
                regime_yes_rate=regime_yes_rate,
                snr=window_snr,
            )
            decision = dres.decision
            entropy = dres.entropy
            signal_streak = {"direction": dres.streak_direction, "count": dres.streak_count}

            if decision == "HOLD":
                if dres.reason in ("zone", "long_consensus", "short_consensus"):
                    _diag_skipped_zone += 1
                elif dres.reason in ("entropy", "long_entropy"):
                    _diag_skipped_entropy += 1
                elif dres.reason == "consecutive":
                    _diag_skipped_consec += 1
                elif dres.reason in ("regime_short_block", "regime_long_block"):
                    _diag_skipped_regime += 1
                elif dres.reason == "breakeven_gate":
                    _diag_skipped_breakeven += 1
                else:
                    _diag_skipped_edge += 1
                continue

            if pos["trade_count"] >= max_trades_mkt:
                continue

            # Trade cooldown: mirrors paper/live trader's trade_cooldown_seconds.
            # 60s cooldown / 5s per step = 12 steps between trades.
            if cooldown_steps > 0 and pos["last_trade_tick"] is not None:
                if (tick_idx - pos["last_trade_tick"]) < cooldown_steps:
                    continue

            if decision == "LONG":
                # Check total market budget (power-law allowance — mirrors paper/live trader)
                _mkt_total = pos["invested_yes"] + pos["invested_no"]
                if _mkt_total >= _market_allowance:
                    continue

                if pos["no_shares"] > 0.0:
                    allow, _ = _should_allow_hedge(
                        avg_yes_price=pos["invested_yes"] / max(pos["yes_shares"], 1e-9) if pos["yes_shares"] > 0 else current_price,
                        avg_no_price=pos["invested_no"] / max(pos["no_shares"], 1e-9),
                        confidence=current_price,
                        hedge_moderate_threshold=hedge_moderate,
                        hedge_fractional_allowance=hedge_frac_allow,
                    )
                    if not allow:
                        continue

                effective_p, contract_price = compute_effective_probability(
                    decision="LONG",
                    pred_value=pred_value,
                    yes_price=current_price,
                    edge_threshold_long=long_edge_threshold,
                    edge_threshold_short=short_edge_threshold,
                    adaptive_kelly=use_adaptive_kelly,
                    kelly_p_cap=kelly_p_cap,
                )
                _trade_kelly = scale_kelly_by_conviction(dd_kelly, pred_value, conviction_min_scale, conviction_max_scale) if use_conviction_scaling else dd_kelly
                shares = compute_bet_size(
                    p=effective_p, price=contract_price,
                    bankroll=bankroll, bankroll_at_start=bankroll_at_start,
                    kelly_fraction=_trade_kelly,
                    min_bet_dollars=min_bet_dollars, min_shares=min_shares,
                    share_rounding=share_rounding, is_maker=is_maker,
                    max_position_fraction=_per_trade_frac_dyn,
                    min_position_fraction=min_trade_pos_frac,
                    model_sizing_factor=model_sizing_factor,
                )
                if shares <= 0.0:
                    _diag_skipped_bet += 1
                    continue
                fill = execute_entry_order(
                    side="BUY_YES",
                    price=contract_price,
                    requested_shares=shares,
                    bankroll=bankroll,
                    is_maker=is_maker,
                    exec_cfg=execution_params,
                    step_seed=int(market_idx * 1000 + int(tick_idx)),
                )
                if fill.filled:
                    bankroll -= fill.cost
                    pos["yes_shares"] += fill.filled_shares
                    pos["invested_yes"] += fill.filled_shares * fill.executed_price
                    pos["fees"] += fill.fee
                    pos["trade_count"] += 1
                    pos["last_trade_tick"] = tick_idx
                    n_long_trades += 1
                    if pos["trade_count"] == 1:
                        pos["entry_price"] = current_price
                        pos["entry_pred"] = pred_value
                        pos["entry_divergence"] = pred_value - current_price
                        pos["entry_time_frac"] = float(time_frac_array[tick_idx])

            elif decision == "SHORT":
                # Check total market budget (power-law allowance — mirrors paper/live trader)
                _mkt_total = pos["invested_yes"] + pos["invested_no"]
                if _mkt_total >= _market_allowance:
                    continue

                no_price = max(1e-6, 1.0 - current_price)

                if pos["yes_shares"] > 0.0:
                    allow, _ = _should_allow_hedge(
                        avg_yes_price=pos["invested_yes"] / max(pos["yes_shares"], 1e-9),
                        avg_no_price=pos["invested_no"] / max(pos["no_shares"], 1e-9) if pos["no_shares"] > 0 else no_price,
                        confidence=no_price,
                        hedge_moderate_threshold=hedge_moderate,
                        hedge_fractional_allowance=hedge_frac_allow,
                    )
                    if not allow:
                        continue

                effective_p_no, contract_price = compute_effective_probability(
                    decision="SHORT",
                    pred_value=pred_value,
                    yes_price=current_price,
                    edge_threshold_long=long_edge_threshold,
                    edge_threshold_short=short_edge_threshold,
                    adaptive_kelly=use_adaptive_kelly,
                    kelly_p_cap=kelly_p_cap,
                )
                _trade_kelly = scale_kelly_by_conviction(dd_kelly, pred_value, conviction_min_scale, conviction_max_scale) if use_conviction_scaling else dd_kelly
                shares = compute_bet_size(
                    p=effective_p_no, price=contract_price,
                    bankroll=bankroll, bankroll_at_start=bankroll_at_start,
                    kelly_fraction=_trade_kelly,
                    min_bet_dollars=min_bet_dollars, min_shares=min_shares,
                    share_rounding=share_rounding, is_maker=is_maker,
                    max_position_fraction=_per_trade_frac_dyn,
                    min_position_fraction=min_trade_pos_frac,
                    model_sizing_factor=model_sizing_factor,
                )
                if shares <= 0.0:
                    _diag_skipped_bet += 1
                    continue
                fill = execute_entry_order(
                    side="BUY_NO",
                    price=contract_price,
                    requested_shares=shares,
                    bankroll=bankroll,
                    is_maker=is_maker,
                    exec_cfg=execution_params,
                    step_seed=int(market_idx * 1000 + int(tick_idx)),
                )
                if fill.filled:
                    bankroll -= fill.cost
                    pos["no_shares"] += fill.filled_shares
                    pos["invested_no"] += fill.filled_shares * fill.executed_price
                    pos["fees"] += fill.fee
                    pos["trade_count"] += 1
                    pos["last_trade_tick"] = tick_idx
                    n_short_trades += 1
                    if pos["trade_count"] == 1:
                        pos["entry_price"] = current_price
                        pos["entry_pred"] = pred_value
                        pos["entry_divergence"] = current_price - pred_value
                        pos["entry_time_frac"] = float(time_frac_array[tick_idx])

        # --- Settle at market end ---
        yes_shares = pos["yes_shares"]
        no_shares  = pos["no_shares"]
        if yes_shares > 0.0 or no_shares > 0.0:
            settlement = settle_market_position(
                resolution_yes=resolution,
                yes_shares=yes_shares,
                no_shares=no_shares,
                invested_yes=pos["invested_yes"],
                invested_no=pos["invested_no"],
                fees_paid=pos["fees"],
            )
            bankroll += settlement.payout
            trades.append({
                "market_slug":      slug,
                "direction":        1.0 if yes_shares >= no_shares else -1.0,
                "resolution_yes":   resolution,
                "yes_shares":       yes_shares,
                "no_shares":        no_shares,
                "invested":         settlement.invested,
                "bankroll_at_start": bankroll_at_start,
                "pnl":              settlement.pnl,
                "fees":             settlement.fees_paid,
                "entry_price":      pos.get("entry_price"),
                "entry_pred":       pos.get("entry_pred"),
                "entry_divergence": pos.get("entry_divergence"),
                "entry_time_frac":  pos.get("entry_time_frac"),
                "bankroll":         bankroll,
            })

        equity_points.append(bankroll)
        peak_bankroll = max(peak_bankroll, bankroll)
        n_processed += 1
        if use_regime_filter:
            recent_resolutions.append(resolution)

        if not quiet and (n_processed % 50 == 0 or market_idx == len(all_slugs) - 1):
            print(f"\r  Processed {n_processed} markets | BR=${bankroll:.2f} | "
                  f"Trades={len(trades)} (L={n_long_trades},S={n_short_trades})", end="", flush=True)

    _p("\n")

    # ------------------------------------------------------------------ #
    # 5. Summary                                                           #
    # ------------------------------------------------------------------ #
    equity_curve = pd.Series(equity_points)
    trades_df    = pd.DataFrame(trades)
    summary      = summarize_performance(equity_curve, trades_df, n_markets=n_processed)

    _p("--- Trade Filter Diagnostics ---")
    if _diag_skipped_load > 0:
        _p(f"  Load/label failed (skipped): {_diag_skipped_load}")
    _p(f"  Scaler mismatch (skipped):  {_diag_skipped_scaler}")
    _p(f"  Zone blocked:               {_diag_skipped_zone}")
    _p(f"  Entropy (uncertain):        {_diag_skipped_entropy}")
    _p(f"  Consecutive signal:         {_diag_skipped_consec}")
    _p(f"  Regime adjusted (steps):    {_diag_skipped_regime}")
    _p(f"  Break-even gate:            {_diag_skipped_breakeven}")
    _p(f"  Edge/HOLD decision:         {_diag_skipped_edge}")
    _p(f"  Bet size too small:         {_diag_skipped_bet}")
    if _diag_divergences:
        divs = np.array(_diag_divergences)
        frac_above = float((divs > edge_threshold).mean())
        _p(f"  |price-pred| stats: mean={divs.mean():.3f} std={divs.std():.3f} "
           f"max={divs.max():.3f} frac>{edge_threshold:.2f}={frac_above:.1%}")

    _p("--- Backtest Complete ---")
    _p(f"Markets Processed: {n_processed}")
    _p(f"Final Bankroll:  ${summary.final_bankroll:.2f}")
    _p(f"Total Return:    {summary.total_return*100:.2f}%")
    _p(f"Total Trades:    {summary.n_trades} (LONG={n_long_trades}, SHORT={n_short_trades})")
    _p(f"Hit Rate:        {summary.hit_rate*100:.2f}%")
    _p(f"Profit Factor:   {summary.profit_factor:.2f}")
    _p(f"Max Drawdown:    {summary.max_drawdown*100:.2f}%")
    _p(f"Sharpe:          {summary.sharpe:.3f}")
    _p(f"Avg Mkt Invest:  {summary.avg_market_investment_fraction*100:.2f}%")

    gates = config.raw.get("backtest", {}).get("objective_gates", {})
    if gates:
        tpm = summary.trades_per_market
        avg_inv = summary.avg_market_investment_fraction
        pass_pf   = summary.profit_factor >= float(gates.get("min_profit_factor", 0.0))
        pass_sh   = summary.sharpe >= float(gates.get("min_sharpe", 0.0))
        pass_tpm  = tpm >= float(gates.get("min_trades_per_market", 0.0))
        pass_nt   = summary.n_trades >= int(gates.get("min_total_trades", 0))
        min_avg_inv = float(gates.get("min_avg_market_investment_fraction", 0.0))
        max_avg_inv = float(gates.get("max_avg_market_investment_fraction", 1.0))
        pass_avg_inv = (avg_inv >= min_avg_inv) and (avg_inv <= max_avg_inv)
        gate_pass = pass_pf and pass_sh and pass_tpm and pass_nt and pass_avg_inv

        _p("\n--- Objective Gate ---")
        _p(f"  Trades per market: {tpm:.3f}  (target>={gates.get('min_trades_per_market', 0)})  {'PASS' if pass_tpm else 'FAIL'}")
        _p(f"  Profit factor:     {summary.profit_factor:.2f}  (target>={gates.get('min_profit_factor', 0)})  {'PASS' if pass_pf else 'FAIL'}")
        _p(f"  Sharpe:            {summary.sharpe:.3f}  (target>={gates.get('min_sharpe', 0)})  {'PASS' if pass_sh else 'FAIL'}")
        _p(f"  Total trades:      {summary.n_trades}    (target>={gates.get('min_total_trades', 0)})  {'PASS' if pass_nt else 'FAIL'}")
        _p(f"  Avg market invest: {avg_inv:.3f}  (target={min_avg_inv:.3f}..{max_avg_inv:.3f})  {'PASS' if pass_avg_inv else 'FAIL'}")
        _p(f"  Gate result:       {'PASS' if gate_pass else 'FAIL'}")

        if not gate_pass:
            _p("  Suggestions:")
            if not pass_tpm:
                _p("    - Lift trade frequency: raise max_trades_per_market, widen price zone, or lower edge thresholds within tuning_bounds.")
            if not pass_pf or not pass_sh:
                _p("    - Improve quality: increase edge thresholds slightly, tighten entropy/consensus, or reduce per_trade_position_fraction.")
            if not pass_avg_inv:
                _p("    - Increase deployment: raise per_trade_position_fraction / kelly_fraction, or add a position-size floor.")
            if summary.max_drawdown < 0 and abs(summary.max_drawdown) > 0.2:
                _p("    - Drawdown high: lower kelly_fraction or enable stricter dd_guard settings.")

    # ------------------------------------------------------------------ #
    # Break-even Analysis by Price Zone                                    #
    # Shows hit rate vs required break-even accuracy for each zone        #
    # ------------------------------------------------------------------ #
    if not trades_df.empty and "entry_price" in trades_df.columns:
        _p("\n--- Break-Even Analysis by Price Zone ---")
        _p(f"  {'Zone':<12} {'BE_Acc':>7} {'HitRate':>8} {'Margin':>8} {'Trades':>7} {'PnL':>10} {'Status':<10}")
        zone_edges = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
        for z0, z1 in zip(zone_edges[:-1], zone_edges[1:]):
            mask = (trades_df["entry_price"] >= z0) & (trades_df["entry_price"] < z1)
            z_trades = trades_df[mask]
            if z_trades.empty:
                continue
            z_count = len(z_trades)
            # direction: 1=LONG (YES), -1=SHORT (NO)
            # For LONG: break-even at entry_price. For SHORT: break-even at 1-entry_price.
            z_long = z_trades[z_trades["direction"] >= 0]
            z_short = z_trades[z_trades["direction"] < 0]
            # Hit = pnl > 0
            z_hits = (z_trades["pnl"] > 0).sum()
            z_hit_rate = z_hits / z_count
            z_pnl = z_trades["pnl"].sum()
            # Weighted break-even: avg entry price for longs, avg (1-entry) for shorts
            long_be = float(z_long["entry_price"].mean()) if len(z_long) > 0 else 0.0
            short_be = float((1.0 - z_short["entry_price"]).mean()) if len(z_short) > 0 else 0.0
            n_long_z = len(z_long); n_short_z = len(z_short)
            avg_be = (long_be * n_long_z + short_be * n_short_z) / max(z_count, 1)
            margin = z_hit_rate - avg_be
            status = "PROFITABLE" if margin > 0.02 else ("BREAKEVEN" if margin > -0.02 else "LOSING")
            mid = (z0 + z1) / 2
            _p(f"  {z0:.2f}-{z1:.2f}     {avg_be:>7.1%} {z_hit_rate:>8.1%} {margin:>+8.1%} {z_count:>7} {z_pnl:>+10.2f}  {status}")
        _p("")

    return BacktestResult(equity_curve=equity_curve, trades=trades_df, summary=summary)


if __name__ == "__main__":
    import argparse as _ap
    from NN_Poly_bot.config.env import load_config
    from NN_Poly_bot.analysis.backtest_analysis import analyze

    _parser = _ap.ArgumentParser()
    _parser.add_argument(
        "--holdout", action="store_true",
        help="Run only on held-out test markets (never seen during training). "
             "Requires market_split.json in artifacts/.",
    )
    _args = _parser.parse_args()

    cfg = load_config()

    if _args.holdout:
        # Override config in-memory to activate the test-only filter
        cfg.raw.setdefault("backtest", {})["only_test_markets"] = True
        cfg.raw["backtest"]["rotate_backtest_windows"] = False  # use ALL test markets
        print("[backtester] Holdout mode: restricting to test markets from market_split.json")

    result = run_backtest(cfg)
    if not result.trades.empty:
        suffix = "_holdout" if _args.holdout else ""
        trades_csv = cfg.artifacts_root / f"backtest_trades{suffix}.csv"
        equity_csv = cfg.artifacts_root / f"backtest_equity{suffix}.csv"
        result.trades.to_csv(trades_csv, index=False)
        result.equity_curve.to_csv(equity_csv, index=False)
        print(f"Saved trades -> {trades_csv}")
        print(f"Saved equity -> {equity_csv}")
    analyze(result.trades, result.equity_curve, cfg.raw)
