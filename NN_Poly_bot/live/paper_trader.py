from __future__ import annotations

import csv
import json
import math
import hashlib
import sys
import time
import joblib
import numpy as np
import torch
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from NN_Poly_bot.config.env import Config
from NN_Poly_bot.models.model_registry import build_model
from NN_Poly_bot.backtesting.backtester import _should_allow_hedge
from NN_Poly_bot.training.checkpoints import load_checkpoint
from NN_Poly_bot.data.loader import load_market_summaries
from NN_Poly_bot.live.live_features import (
    get_live_features_raw, get_live_time_grid_features, get_live_time_grid_at_step,
    get_latest_btc_price, fetch_resolved_winner, get_vwap_at_step,
    start_ptb_scrape, wait_for_ptb, get_cached_ptb, _PTB_SOURCE,
)
from NN_Poly_bot.live.state_writer import DashboardStateWriter
from NN_Poly_bot.core.strategy_engine import StrategyParams, decide_trade_action
from NN_Poly_bot.core.risk_engine import compute_dd_kelly, compute_effective_probability, compute_bet_size, scale_kelly_by_conviction, scale_kelly_by_price_zone, compute_market_allowance
from NN_Poly_bot.core.symmetry import resolve_symmetric_trading_params
from NN_Poly_bot.core.execution_model import ExecutionParams, execute_entry_order

# ── ANSI colours (Windows 10+/11 and all POSIX terminals) ───────────────────
_G   = "\033[92m"   # bright green
_R   = "\033[91m"   # bright red
_Y   = "\033[93m"   # bright yellow
_C   = "\033[96m"   # bright cyan
_M   = "\033[95m"   # magenta
_W   = "\033[1m"    # bold
_DIM = "\033[2m"    # dim
_X   = "\033[0m"    # reset all


def _clr(text: str, code: str) -> str:
    return f"{code}{text}{_X}"


# ─────────────────────────────────────────────────────────────────────────────
class PaperTrader:
    """
    Live paper trader — consensus-alignment strategy.

    Filters applied (same order as backtester):
      1. Time-fraction gate  (only first max_eval_tick_fraction of market)
      2. Symmetric price zone [sym_zone_min, sym_zone_max]
      3. Entropy < entropy_threshold  (model confidence)
      3. evaluate_trade: edge threshold + max_divergence band
      3b. Stricter long_entropy_threshold for LONG signals
      3c. long_yes_min — LONGs only when market already prices YES >= long_yes_min
      3d. short_yes_max — SHORTs only when market already prices YES <= short_yes_max
      4. Consecutive signal filter (default=1, disabled)
      5. Regime gate (optional, default OFF — consensus filters replace it)

    Consensus-alignment principle (empirical from backtest analysis):
      The model wins when aligned with market consensus (trend-following),
      and loses when contrarian.  Filters 3c/3d enforce this structurally.
    """

    def __init__(self, config: Config):
        self.config  = config
        live_cfg     = config.raw.get("live", {})
        backtest_cfg = config.raw.get("backtest", {})
        train_cfg    = config.raw.get("training", {})
        # Paper-trader is forced to time-grid parity mode (poly ticks + poly OB + BTC ticks).
        self.require_all_data = True
        self.config.raw.setdefault("data", {})["require_all_data"] = True

        self.seq_len = int(train_cfg.get("seq_len", 150))
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Model ─────────────────────────────────────────────────────────────
        scaler_path = config.artifacts_root / "feature_scaler.pkl"
        if not scaler_path.exists():
            raise FileNotFoundError(f"Missing scaler: {scaler_path}")
        self.scaler = joblib.load(scaler_path)

        model_path = config.artifacts_root / "sequence_model_reg.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")
        checkpoint = load_checkpoint(model_path)
        self.feature_columns = None
        cols_path = self.config.artifacts_root / "feature_columns.json"
        if cols_path.exists():
            try:
                self.feature_columns = json.loads(cols_path.read_text("utf-8"))
            except Exception:
                self.feature_columns = None
        contract_cfg = str(self.config.raw.get("model", {}).get("contract_version", "")).strip()
        if contract_cfg and checkpoint.model_contract_version and checkpoint.model_contract_version != contract_cfg:
            raise RuntimeError(
                f"Model contract mismatch: checkpoint={checkpoint.model_contract_version} config={contract_cfg}"
            )
        if isinstance(self.feature_columns, list) and self.feature_columns and checkpoint.feature_columns_hash:
            cols_payload = json.dumps(list(self.feature_columns), separators=(",", ":"), ensure_ascii=True)
            cols_hash = hashlib.sha256(cols_payload.encode("utf-8")).hexdigest()
            if checkpoint.feature_columns_hash != cols_hash:
                pretrain_cols_path = self.config.artifacts_root / "feature_columns_pretrain.json"
                fallback_cols = None
                if pretrain_cols_path.exists():
                    try:
                        pre_cols = json.loads(pretrain_cols_path.read_text("utf-8"))
                        pre_payload = json.dumps(list(pre_cols), separators=(",", ":"), ensure_ascii=True)
                        pre_hash = hashlib.sha256(pre_payload.encode("utf-8")).hexdigest()
                        if pre_hash == checkpoint.feature_columns_hash:
                            fallback_cols = list(pre_cols)
                    except Exception:
                        fallback_cols = None
                if fallback_cols is not None:
                    print("[paper_trader] WARN: feature_columns hash mismatch, using feature_columns_pretrain.json")
                    self.feature_columns = fallback_cols
                else:
                    raise RuntimeError(
                        "feature_columns hash mismatch with checkpoint metadata. "
                        "Retrain model or restore matching artifacts."
                    )

        self.model = build_model(
            arch_type=getattr(checkpoint, "arch_type", "lstm"),
            input_dim=checkpoint.input_dim,
            config=config,
            hidden_dim=checkpoint.hidden_dim,
            num_layers=checkpoint.num_layers,
            dropout=checkpoint.dropout,
            use_attention=getattr(checkpoint, "use_attention", False),
            use_dual_output=getattr(checkpoint, "use_dual_output", False),
        ).to(self.device)
        self.model.load_state_dict(checkpoint.state_dict, strict=False)
        self.model.eval()

        # Ensemble: load all members from manifest when use_ensemble is enabled.
        self.models = [self.model]
        backtest_cfg = config.raw.get("backtest", {})
        _manifest_path = config.artifacts_root / "ensemble_manifest.json"
        if bool(backtest_cfg.get("use_ensemble", False)) and _manifest_path.exists():
            try:
                _manifest = json.loads(_manifest_path.read_text("utf-8"))
                _arch_types = _manifest.get("arch_types", [])
                _ens_models = []
                for _idx, _path_str in enumerate(_manifest.get("paths", [])):
                    _p = Path(_path_str)
                    if _p.exists():
                        _ckpt = load_checkpoint(_p)
                        _arch = _arch_types[_idx] if _idx < len(_arch_types) else getattr(_ckpt, "arch_type", "lstm")
                        _m = build_model(
                            arch_type=_arch,
                            input_dim=_ckpt.input_dim,
                            config=config,
                            hidden_dim=_ckpt.hidden_dim,
                            num_layers=_ckpt.num_layers,
                            dropout=_ckpt.dropout,
                            use_attention=getattr(_ckpt, "use_attention", False),
                            use_dual_output=getattr(_ckpt, "use_dual_output", False),
                        ).to(self.device)
                        _m.load_state_dict(_ckpt.state_dict, strict=False)
                        _m.eval()
                        _ens_models.append(_m)
                if _ens_models:
                    self.models = _ens_models  # replace primary with ensemble members
                    print(f"[paper_trader] Ensemble: {len(self.models)} members loaded")
                else:
                    print("[paper_trader] WARN: Ensemble manifest has no valid members.")
            except Exception as e:
                print(f"[paper_trader] WARN: Ensemble loading failed: {e}. Using single model.")


        # Platt scaling (backward compat with old {"temperature": T} format)
        self._platt_a = 1.0
        self._platt_b = 0.0
        temp_path = config.artifacts_root / "temperature.json"
        if temp_path.exists():
            try:
                _td = json.loads(temp_path.read_text("utf-8"))
                if _td.get("mode") == "platt":
                    self._platt_a = float(_td.get("a", 1.0))
                    self._platt_b = float(_td.get("b", 0.0))
                else:
                    self._platt_a = float(_td.get("temperature", 1.0))
                self._platt_a = max(1.0, self._platt_a)  # never sharpen
            except Exception:
                pass
        self._temperature = self._platt_a  # keep alias for status line

        # Target type
        self.target_type = "regression"
        target_path = config.artifacts_root / "target_type.json"
        if target_path.exists():
            try:
                self.target_type = json.loads(target_path.read_text("utf-8")).get("target", "regression")
            except Exception:
                pass
        config.raw["target_type"] = self.target_type

        # ── EWMA dynamic model weighter ───────────────────────────────────────
        from NN_Poly_bot.core.dynamic_weights import EWMAModelWeighter
        self._ewma_weighter = EWMAModelWeighter(n_models=len(self.models), alpha=0.1)

        # ── Optional meta-learner ─────────────────────────────────────────────
        self._meta_learner = None
        self._meta_feature_cols: list[str] | None = None
        if bool(backtest_cfg.get("use_meta_learner", False)):
            _ml_path = config.artifacts_root / "meta_learner.pkl"
            _mf_path = config.artifacts_root / "meta_learner_features.json"
            if _ml_path.exists() and _mf_path.exists():
                try:
                    import joblib as _jl
                    self._meta_learner = _jl.load(_ml_path)
                    self._meta_feature_cols = json.loads(_mf_path.read_text("utf-8"))
                    print(f"[paper_trader] Meta-learner: loaded ({len(self._meta_feature_cols)} features)")
                except Exception as _me:
                    print(f"[paper_trader] WARN: Meta-learner load failed: {_me}")
            else:
                print("[paper_trader] WARN: use_meta_learner=true but meta_learner.pkl not found. "
                      "Run: python -m NN_Poly_bot.training.train_meta_learner")

        # ── Rolling LSTM buffer ───────────────────────────────────────────────
        self.buffer = deque(maxlen=self.seq_len)

        # ── Strategy parameters (backtest_cfg → live_cfg overrides) ──────────
        self.starting_balance   = float(live_cfg.get("starting_balance", 100.0))
        self.balance            = self.starting_balance
        self.max_pos_frac       = float(live_cfg.get("max_position_fraction",
                                         backtest_cfg.get("max_position_fraction", 0.05)))
        self.kelly_fraction     = float(live_cfg.get("kelly_fraction",
                                         backtest_cfg.get("kelly_fraction", 0.15)))
        self.max_trades_mkt     = int(live_cfg.get("max_trades_per_market",
                                       backtest_cfg.get("max_trades_per_market", 1)))
        self.hedge_cert_thresh  = float(live_cfg.get("hedge_certainty_threshold",
                                         backtest_cfg.get("hedge_certainty_threshold", 0.85)))
        self.trade_cooldown     = float(live_cfg.get("trade_cooldown_seconds", 5.0))
        self.enforce_zone       = bool(live_cfg.get("enforce_price_zone", True))
        self.order_type         = str(live_cfg.get("order_type", "taker")).lower()
        self.is_maker           = self.order_type in ("maker", "limit", "post_only")
        self.slippage_seconds   = float(live_cfg.get("slippage_seconds", 0.0))
        self.min_bet_dollars    = float(backtest_cfg.get("min_bet_dollars", 1.0))
        self.min_shares         = float(backtest_cfg.get("min_shares", 5.0))
        self.share_rounding     = float(backtest_cfg.get("share_rounding", 0.1))
        self.hedge_mod_thresh   = float(backtest_cfg.get("hedge_moderate_threshold", 0.70))
        self.hedge_frac_allow   = float(backtest_cfg.get("hedge_fractional_allowance", 1.5))
        self.adaptive_kelly     = bool(backtest_cfg.get("adaptive_kelly", True))
        self.kelly_p_cap        = float(backtest_cfg.get("kelly_p_cap", 0.99))
        self.use_dd_guard       = bool(backtest_cfg.get("use_drawdown_guard", True))
        self.dd_reduce          = float(backtest_cfg.get("dd_reduce_threshold", 0.12))
        self.dd_hard            = float(backtest_cfg.get("dd_hard_threshold", 0.20))
        self.use_conviction_scaling = bool(live_cfg.get("use_conviction_scaling",
                                            backtest_cfg.get("use_conviction_scaling", False)))
        self.conviction_min_scale   = float(live_cfg.get("conviction_min_scale",
                                             backtest_cfg.get("conviction_min_scale", 0.5)))
        self.conviction_max_scale   = float(live_cfg.get("conviction_max_scale",
                                             backtest_cfg.get("conviction_max_scale", 1.2)))
        self._peak_balance      = self.balance
        # Realized-balance tracking: only updates after market resolution.
        # Kill switch uses these to avoid false triggers from mid-market
        # balance drops (buying shares lowers cash but shares hold value).
        self._realized_balance = self.balance
        self._peak_realized    = self.balance

        # ── Kill switch (mirrors live_trader) ─────────────────────────────────
        self.drawdown_kill_fraction     = float(live_cfg.get("drawdown_kill_fraction", 0.20))
        self.profit_protect_threshold   = float(live_cfg.get("profit_protect_threshold", 0.25))
        self.profit_protect_kill_frac   = float(live_cfg.get("profit_protect_kill_fraction", 0.12))

        # ── Trailing hit-rate guard ────────────────────────────────────────────
        _trailing_window = int(live_cfg.get("trailing_hitrate_window", 15))
        self._trailing_outcomes: deque = deque(maxlen=_trailing_window)
        self._trailing_hitrate_min = float(live_cfg.get("trailing_hitrate_min", 0.42))

        sym = resolve_symmetric_trading_params(config, strict=True)

        # Edge / divergence
        self.edge_threshold     = float(live_cfg.get("edge_threshold",
                                         sym.edge_threshold))
        self.long_edge_threshold = self.edge_threshold
        self.short_edge_threshold = self.edge_threshold
        self.allow_long         = bool(live_cfg.get("allow_long",
                                         backtest_cfg.get("allow_long", True)))
        self.allow_short        = bool(live_cfg.get("allow_short",
                                         backtest_cfg.get("allow_short", True)))
        self.max_divergence     = float(live_cfg.get("max_divergence_threshold",
                                         backtest_cfg.get("max_divergence_threshold", 0.35)))

        # Entropy filters (v23)
        self.entropy_threshold      = float(live_cfg.get("entropy_threshold",
                                             sym.entropy_threshold))
        self.long_entropy_threshold = self.entropy_threshold
        # Price floor for LONGs: only trade when market already favors YES
        self.long_yes_min           = sym.long_yes_min
        # Price ceiling for SHORTs: only trade when market already favors NO (YES < threshold)
        self.short_yes_max          = sym.short_yes_max

        # Zone
        self.sym_zone_min = float(live_cfg.get("symmetric_zone_min",
                                   backtest_cfg.get("symmetric_zone_min", 0.35)))
        self.sym_zone_max = float(live_cfg.get("symmetric_zone_max",
                                   backtest_cfg.get("symmetric_zone_max", 0.65)))

        # Consecutive signal
        self.consec_required  = int(live_cfg.get("consecutive_signals_required",
                                     backtest_cfg.get("consecutive_signals_required", 1)))
        self._signal_streak: dict[str, dict] = {}

        # Regime filter — tracks ALL market outcomes, not just bet ones.
        # Matches backtester behaviour: every observed market contributes to the rolling YES-rate.
        self.use_regime_filter    = bool(live_cfg.get("use_regime_filter",
                                         backtest_cfg.get("use_regime_filter", True)))
        self.regime_window        = int(live_cfg.get("regime_window",
                                        backtest_cfg.get("regime_window", 20)))
        self.regime_min_obs       = int(live_cfg.get("regime_min_obs",
                                        backtest_cfg.get("regime_min_obs", 5)))
        self.regime_yes_threshold = float(live_cfg.get("regime_yes_threshold",
                                          backtest_cfg.get("regime_yes_threshold", 0.60)))
        self.regime_no_threshold  = float(live_cfg.get("regime_no_threshold",
                                          backtest_cfg.get("regime_no_threshold", 0.40)))
        self._recent_resolutions: deque[float] = deque(maxlen=self.regime_window)
        exec_cfg = backtest_cfg.get("execution_model", {})
        _taker_offset = float(live_cfg.get("taker_offset", 0.0)) if not self.is_maker else 0.0
        self.execution_params = ExecutionParams(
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
        _snr_thresh = float(live_cfg.get("snr_abstention_threshold",
                            backtest_cfg.get("snr_abstention_threshold", 0.0)))
        _breakeven_margin = float(live_cfg.get("breakeven_margin",
                                  backtest_cfg.get("breakeven_margin", 0.0)))
        _conviction_floor = float(live_cfg.get("conviction_floor",
                                  backtest_cfg.get("conviction_floor", 0.02)))
        self.strategy_params = StrategyParams(
            target_type=self.target_type,
            is_maker=self.is_maker,
            enforce_zone=self.enforce_zone,
            sym_zone_min=self.sym_zone_min,
            sym_zone_max=self.sym_zone_max,
            edge_threshold=self.edge_threshold,
            long_edge_threshold=self.long_edge_threshold,
            short_edge_threshold=self.short_edge_threshold,
            allow_long=self.allow_long,
            allow_short=self.allow_short,
            max_divergence=self.max_divergence,
            entropy_threshold=self.entropy_threshold,
            long_entropy_threshold=self.long_entropy_threshold,
            long_yes_min=self.long_yes_min,
            short_yes_max=self.short_yes_max,
            consec_required=self.consec_required,
            use_regime_filter=self.use_regime_filter,
            regime_yes_threshold=self.regime_yes_threshold,
            regime_no_threshold=self.regime_no_threshold,
            snr_threshold=_snr_thresh,
            breakeven_margin=_breakeven_margin,
            taker_offset=_taker_offset,
            conviction_floor=_conviction_floor,
        )
        # Per-market tracking for regime — ALL markets, whether traded or not
        self._market_last_yes: dict[str, float] = {}   # last seen YES price per market
        self._market_end_ts:   dict[str, float] = {}   # end_ts per market
        self._market_slug_by_token: dict[str, str] = {}  # token_id -> slug (for Gamma API)
        self._regimed_markets: set[str] = set()        # markets already added to regime

        # Live tick gate
        self.min_live_ticks       = int(live_cfg.get("min_live_ticks_to_trade", 10))
        self._market_tick_counts: dict[str, int] = {}

        # Per-trade position fraction (individual trade cap).
        # Default equals full per-market cap (no split across trades).
        _default_per_trade = self.max_pos_frac
        self.per_trade_pos_frac = float(live_cfg.get("per_trade_position_fraction",
                                         backtest_cfg.get("per_trade_position_fraction",
                                                          _default_per_trade)))
        self.min_trade_pos_frac = float(
            live_cfg.get(
                "min_trade_position_fraction",
                backtest_cfg.get("min_trade_position_fraction", 0.0),
            )
        )

        # Position state
        self.positions: dict[str, dict] = {}
        self.current_token_id: str | None = None
        self._bankroll_at_start: dict[str, float] = {}
        self._market_allowance: dict[str, float] = {}   # power-law allowance frozen at market open

        # Per-market evaluated-step tracker (mirrors backtester valid_ends loop)
        # Key: slug or token_id; Value: set of step indices already evaluated this market
        self._evaluated_steps: dict[str, set] = {}

        # ── Session tracking ──────────────────────────────────────────────────
        self._session_start   = time.time()
        self._tick_count      = 0
        self._n_wins          = 0
        self._n_losses        = 0
        self._gross_wins      = 0.0
        self._gross_losses    = 0.0
        self._completed_trades: list[dict] = []

        # ── Session management (Tier 1) ───────────────────────────────────────
        self._session_balance_start   = self.balance
        self._session_stopped         = False
        self._hour_trade_deque: deque = deque()   # entry timestamps for rate-limiting
        self.session_loss_limit_frac  = float(live_cfg.get("session_loss_limit_fraction", 0.0))
        self.session_profit_lock_frac = float(live_cfg.get("session_profit_lock_fraction", 0.0))
        self.profit_lock_kelly_scale  = float(live_cfg.get("profit_lock_kelly_scale", 1.0))
        self.max_trades_per_hour      = int(live_cfg.get("max_trades_per_hour", 0))
        self.min_effective_edge       = float(live_cfg.get("min_effective_edge", 0.0))
        self.taker_offset             = float(live_cfg.get("taker_offset", 0.0))
        # Last inference state (for display when filters skip early)
        self._last_pred       = 0.5
        self._last_entropy    = 0.693
        self._last_div        = 0.0

        # ── Per-market diagnostics ────────────────────────────────────────────
        self._diag_counts: dict = {
            "steps": 0, "snr_abstain": 0, "conviction_floor": 0, "entropy": 0, "edge": 0,
            "consecutive": 0, "zone": 0, "consensus": 0, "ev_gate": 0, "traded": 0,
        }
        self._diag_snr_vals: list = []
        self._diag_ent_vals: list = []
        self._diag_div_vals: list = []
        self._diag_slug: str = ""

        # ── Decision log ──────────────────────────────────────────────────────
        log_str = live_cfg.get("decision_log_path",
                               str(config.artifacts_root / "live_decisions.csv"))
        self.log_path = Path(log_str)
        self._init_log()

        # ── Dashboard state writer ────────────────────────────────────────────
        dash_cfg = config.raw.get("dashboard", {})
        self._state_writer: Optional[DashboardStateWriter] = None
        if bool(dash_cfg.get("enabled", True)):
            self._state_writer = DashboardStateWriter(
                state_dir=config.dashboard_state_dir,
                mode="paper",
                label="Paper Trader",
                starting_balance=self.starting_balance,
                write_interval_seconds=float(dash_cfg.get("state_write_interval_seconds", 1.0)),
                history_retention_days=int(dash_cfg.get("history_retention_days", 7)),
                stable_id="paper",
            )
        # Per-market chart history for dashboard
        self._position_value_history: list = []
        self._btc_price_history: list = []
        self._btc_entry_price: Optional[float] = None

        # ── Optional Binance 5m bundles ───────────────────────────────────────
        self._binance_5m_bundle = None
        self._model_b_5m_bundle = None
        _b5m_cfg = config.raw.get("binance_5m", {})
        if bool(_b5m_cfg.get("enabled", False)):
            try:
                from NN_Poly_bot.binance_5m.inference_5m import load_model_a_5m_bundle
                from NN_Poly_bot.binance_5m.model_b_5m import load_model_b_5m
                _b5m_artifacts = config.artifacts_root / "binance_5m"
                self._binance_5m_bundle = load_model_a_5m_bundle(
                    artifacts_dir=_b5m_artifacts, device=self.device
                )
                if bool(_b5m_cfg.get("model_b", {}).get("enabled", False)):
                    self._model_b_5m_bundle = load_model_b_5m(_b5m_artifacts)
                print("[paper_trader] Binance 5m system loaded")
            except Exception as _e5:
                print(f"[paper_trader] WARN: Binance 5m load failed: {_e5}. Using Poly-only signal.")
                self._binance_5m_bundle = None
                self._model_b_5m_bundle = None

        # ── Startup ───────────────────────────────────────────────────────────
        self._print_banner(checkpoint)
        if self._state_writer is not None:
            print(f"  Dashboard  {config.dashboard_state_dir / (self._state_writer.bot_id + '.json')}")

        # ── PTB repair scan ───────────────────────────────────────────────────
        # Background: find any slugs in full_ticks that are missing or failed in
        # chainlink_prices.json and re-scrape them. Non-blocking.
        if live_cfg.get("scrape_price_to_beat", True):
            try:
                from NN_Poly_bot.data.scrape_historical_ptb import (
                    get_slugs_needing_ptb, repair_ptb_background,
                )
                _needing = get_slugs_needing_ptb(config.project_root)
                if _needing:
                    print(f"[paper_trader] PTB repair: {len(_needing)} slugs missing/failed "
                          f"in chainlink_prices.json — retrying in background.")
                    repair_ptb_background(config.project_root, concurrency=2)
                else:
                    print("[paper_trader] PTB repair: chainlink_prices.json is complete.")
            except Exception as _ptb_err:
                print(f"[paper_trader] PTB repair scan skipped: {_ptb_err}")
        warmup_n = int(live_cfg.get("warmup_markets", 8))
        self._warmup(warmup_n)

    # ── Init helpers ─────────────────────────────────────────────────────────

    def _print_banner(self, ckpt) -> None:
        w = 70
        print("=" * w)
        print(f"{'NN POLY-BOT -- PAPER TRADER (consensus-alignment)':^{w}}")
        print("=" * w)
        print(f"  Model     {ckpt.input_dim}->{ckpt.hidden_dim}x{ckpt.num_layers}  "
              f"attn={getattr(ckpt,'use_attention',False)}  "
              f"ensemble={len(self.models)}  T={self._temperature:.4f}")
        print(f"  Balance   ${self.starting_balance:.2f}  "
              f"max_pos={self.max_pos_frac*100:.0f}%  per_trade={self.per_trade_pos_frac*100:.1f}%  "
              f"min_trade={self.min_trade_pos_frac*100:.1f}%  kelly={self.kelly_fraction:.2f}")
        print(f"  Edge      {self.edge_threshold:.2f}  max_div={self.max_divergence:.2f}  "
              f"zone=[{self.sym_zone_min:.2f},{self.sym_zone_max:.2f}]")
        print(f"  DirEdge   long={self.long_edge_threshold:.2f}  short={self.short_edge_threshold:.2f}")
        print(f"  Entropy   <{self.entropy_threshold:.3f} (all)  "
              f"long<{self.long_entropy_threshold:.3f}")
        print(f"  Consensus LONG: YES>={self.long_yes_min:.2f}  "
              f"SHORT: YES<={self.short_yes_max:.2f}  "
              f"(trend-following only)")
        regime_status = (f"ON  yes>{self.regime_yes_threshold:.2f}->blockSHORT  "
                         f"no<{self.regime_no_threshold:.2f}->blockLONG"
                         if self.use_regime_filter else "OFF (consensus filters active)")
        print(f"  Regime    {regime_status}")
        print(f"  DD Guard  {self.use_dd_guard}  "
              f"reduce@{self.dd_reduce*100:.0f}%  hard@{self.dd_hard*100:.0f}%")
        _init_allowance = compute_market_allowance(self.starting_balance)
        _init_dd_limit  = 3.25 * _init_allowance
        print(f"  Sizing    allowance=0.294*B^0.743  per_trade=allowance/3  "
              f"(init: ${_init_allowance:.2f}/mkt, ${_init_allowance/3:.2f}/trade)")
        print(f"  Kill      DD>3.25*allowance_at_peak  "
              f"(init: peak-${_init_dd_limit:.2f})")
        print(f"  Order     {self.order_type}  slippage={self.slippage_seconds:.1f}s  "
              f"max_trades/mkt={self.max_trades_mkt}")
        print(f"  SeqLen    {self.seq_len}  "
              f"(valid_ends: steps {self.seq_len-1}..max_eval_step)")
        print(f"  Filters   edge>={self.edge_threshold:.2f}  "
              f"entropy<{self.entropy_threshold:.3f}  "
              f"long_entropy<{self.long_entropy_threshold:.3f}  "
              f"consec={self.consec_required}")
        print("=" * w)

    def _init_log(self) -> None:
        if self.log_path.exists():
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timestamp", "slug", "token_id", "direction",
                "yes_price", "pred_value", "divergence", "entropy",
                "shares", "cost", "fee",
                "bankroll_before", "bankroll_after",
                "regime_yes_rate", "dd_kelly",
            ])

    def _warmup(self, num_markets: int = 8) -> None:
        """Warm up regime window from recent resolved markets."""
        try:
            summaries = load_market_summaries(self.config)
            if not summaries:
                return

            # Regime window: populate from all historical resolved markets.
            if self.use_regime_filter and len(summaries) > 0:
                for market in summaries:
                    if not isinstance(market, dict):
                        continue
                    winner = market.get("winner", "").lower()
                    if winner in ("yes", "no"):
                        res = 1.0 if winner == "yes" else 0.0
                        self._recent_resolutions.append(res)
                        self._regimed_markets.add(market.get("slug", ""))
                regime_obs = len(self._recent_resolutions)
                if regime_obs > 0:
                    print(f"  Regime     {regime_obs} historical resolutions")

            # Time-grid path: no LSTM buffer to fill — each market builds its
            # own sequence from poly+OB+Binance data accumulated live.
            require_all = self.require_all_data
            if require_all:
                print(f"  Warmup     time-grid mode — buffer warmup skipped (self-contained per market)")
                return

            # Legacy tick-buffer warmup (only for non-time-grid models)
            from NN_Poly_bot.data.preprocess import build_preprocessed_dataset
            from NN_Poly_bot.features.feature_engineering import build_feature_matrix
            import pandas as pd

            slugs = [str(s["slug"]) for s in summaries if isinstance(s, dict) and "slug" in s]
            if not slugs:
                return

            parquet_path = self.config.artifacts_root / "btc_5m_preprocessed.parquet"
            if parquet_path.exists():
                merged = pd.read_parquet(parquet_path)
            else:
                merged = build_preprocessed_dataset(self.config)

            if "market_slug" not in merged.columns:
                return

            recent = slugs[-num_markets:]
            hist = merged[merged["market_slug"].isin(set(recent))].copy()
            if hist.empty:
                return
            if "timestamp" in hist.columns:
                hist = hist.sort_values(["market_slug", "timestamp"])

            feature_columns = self.feature_columns if isinstance(self.feature_columns, list) else None

            _max_frac = float(self.config.raw.get("training", {}).get("max_train_tick_fraction", 0.30))
            parts = []
            for _slug, _grp in hist.groupby("market_slug", sort=False):
                _n = len(_grp)
                parts.append(_grp.iloc[:max(self.seq_len, int(_n * _max_frac))])
            if not parts:
                return
            hist_early = pd.concat(parts, ignore_index=True)
            if "timestamp" in hist_early.columns:
                hist_early = hist_early.sort_values("timestamp")

            X_raw, _ = build_feature_matrix(hist_early, feature_columns=feature_columns, label_column=None)
            if X_raw.size == 0:
                return

            X_sc = self.scaler.transform(X_raw)
            for row in X_sc[-self.seq_len:]:
                self.buffer.append(row)

            n = len(self.buffer)
            print(f"  Warmup     {n} ticks from last {min(num_markets, len(recent))} markets")
        except Exception as exc:
            print(f"  Warmup skipped: {exc}")

    # ── Core helpers ──────────────────────────────────────────────────────────

    def _rolling_yes_rate(self) -> float | None:
        if len(self._recent_resolutions) < self.regime_min_obs:
            return None
        return sum(self._recent_resolutions) / len(self._recent_resolutions)

    def _update_regime(self) -> None:
        """
        Scan all observed markets for expired ones and add their resolution to
        the regime window — regardless of whether the bot placed a trade.

        This mirrors the backtester exactly: every market that passes contributes
        to the rolling YES-rate, so the regime tracks the *actual* market environment,
        not just the biased subset of markets the bot happened to bet on.

        Resolution heuristic (same as _resolve_positions):
          last_yes_price >= 0.90 → YES won
          last_yes_price <= 0.10 → NO won
          otherwise             → inconclusive, skip (very rare edge case)
        """
        if not self.use_regime_filter:
            return
        now = time.time()
        res_threshold = float(self.config.raw.get("data", {}).get("resolution_last_tick_threshold", 0.9))

        for token_id, end_ts in list(self._market_end_ts.items()):
            if token_id in self._regimed_markets:
                continue
            if now < end_ts + 20.0:
                continue

            # Try Gamma API for authoritative oracle resolution
            slug = self._market_slug_by_token.get(token_id, "")
            winner = fetch_resolved_winner(slug) if slug else None

            if winner is not None:
                self._recent_resolutions.append(winner)
                self._regimed_markets.add(token_id)
            elif now >= end_ts + 60.0:
                # Fallback: use last cached tick price after 60s timeout
                last_yes = self._market_last_yes.get(token_id)
                if last_yes is None:
                    self._regimed_markets.add(token_id)  # skip permanently
                elif last_yes >= res_threshold:
                    self._recent_resolutions.append(1.0)
                    self._regimed_markets.add(token_id)
                elif last_yes <= (1.0 - res_threshold):
                    self._recent_resolutions.append(0.0)
                    self._regimed_markets.add(token_id)
                else:
                    self._regimed_markets.add(token_id)  # inconclusive — skip permanently
            # else: oracle not yet resolved, check again next tick

    def _dd_kelly_factor(self) -> float:
        """Matches backtester: just compute_dd_kelly(), no extra scaling."""
        return compute_dd_kelly(
            kelly_fraction=self.kelly_fraction,
            use_drawdown_guard=self.use_dd_guard,
            peak_bankroll=self._peak_realized,
            bankroll=self.balance,
            dd_reduce_threshold=self.dd_reduce,
            dd_hard_threshold=self.dd_hard,
        )

    # ── Kill switch ───────────────────────────────────────────────────────────

    def _has_open_positions(self) -> bool:
        """Return True if any market has shares (open/unsettled position)."""
        for p in self.positions.values():
            if float(p.get("yes_shares", 0)) > 0 or float(p.get("no_shares", 0)) > 0:
                return True
        return False

    def _check_kill_switch(self) -> None:
        """Emergency safety net: exit if realized DD exceeds 3.25 * market_allowance.

        Only checks between markets (skips when open positions exist).
        Backtester has no kill switch — this is purely a real-money safeguard.
        """
        if self._has_open_positions():
            return

        _peak_allowance = compute_market_allowance(self._peak_realized)
        _dd_limit       = 3.25 * _peak_allowance
        kill_threshold  = self._peak_realized - _dd_limit

        if self._realized_balance < kill_threshold:
            dd_from_peak = (self._peak_realized - self._realized_balance) / max(self._peak_realized, 1e-9)
            print(f"\n{'='*66}")
            print(f"{'KILL SWITCH TRIGGERED':^66}")
            print(f"  Peak     : ${self._peak_realized:.2f}  (realized)")
            print(f"  Current  : ${self._realized_balance:.2f}  (realized)")
            print(f"  DD/Peak  : {dd_from_peak*100:.1f}%  (limit ${_dd_limit:.2f} = 3.25 x ${_peak_allowance:.2f})")
            print(f"{'='*66}\n")
            sys.exit(1)

    def _check_session_limits(self) -> bool:
        """Disabled — backtester has no session limits; DD guard is sufficient."""
        return False

    def _entropy(self, p: float) -> float:
        _p = max(1e-7, min(1.0 - 1e-7, p))
        return -(_p * math.log(_p) + (1.0 - _p) * math.log(1.0 - _p))

    # ── Resolution ───────────────────────────────────────────────────────────

    def _resolve_positions(self) -> None:
        now = time.time()
        threshold = float(self.config.raw.get("data", {}).get("resolution_last_tick_threshold", 0.9))
        to_close = []

        for token_id, pos in self.positions.items():
            end_ts = pos.get("end_ts")
            if end_ts is None or now < (end_ts + 15.0):
                continue

            # Try Gamma API for authoritative oracle resolution
            slug = pos.get("slug", "")
            winner = fetch_resolved_winner(slug) if slug else None
            if winner is None and now < (float(end_ts) + 60.0):
                continue  # Oracle not yet resolved; check again next tick

            if winner is not None:
                res_yes = winner
            else:
                # Fallback: use last cached tick prices to determine winner.
                last_yes = float(pos.get("last_yes_price", 0.0))
                last_no  = float(pos.get("last_no_price",  1.0 - last_yes))
                if last_yes >= threshold:
                    res_yes = 1.0
                elif last_no >= threshold:
                    res_yes = 0.0
                elif last_yes > last_no:
                    res_yes = 1.0   # YES side has higher final price -> YES wins
                elif last_no > last_yes:
                    res_yes = 0.0   # NO side has higher final price -> NO wins
                else:
                    res_yes = None  # exactly equal -> refund

            yes_shares = float(pos.get("yes_shares", 0.0))
            no_shares  = float(pos.get("no_shares",  0.0))
            invested   = float(pos.get("invested_yes", 0.0)) + float(pos.get("invested_no", 0.0))
            if res_yes is None:
                payout = invested  # refund
                res_yes = 0.5      # for logging
            else:
                payout = yes_shares * res_yes + no_shares * (1.0 - res_yes)
            pnl        = payout - invested

            self.balance += payout
            if self.balance > self._peak_balance:
                self._peak_balance = self.balance
            # Note: regime is NOT updated here — _update_regime() handles ALL markets uniformly

            # Session stats
            direction = "LONG" if yes_shares >= no_shares else "SHORT"
            self._completed_trades.append({
                "slug": pos.get("slug", "?"), "direction": direction,
                "invested": invested, "payout": payout, "pnl": pnl, "res_yes": res_yes,
            })

            # Log closed trade to dashboard trades file
            if self._state_writer is not None:
                entry_ts = float(pos.get("entry_ts", now))
                self._state_writer.log_trade({
                    "ts_close": round(now),
                    "market_slug": slug,
                    "direction": direction,
                    "entry_price": round(float(pos.get("entry_price", 0.0)), 4),
                    "exit_price": round(res_yes if direction == "LONG" else (1.0 - res_yes), 4),
                    "yes_shares": round(yes_shares if direction == "LONG" else no_shares, 2),
                    "invested": round(invested, 4),
                    "pnl": round(pnl, 4),
                    "pnl_pct": round(pnl / invested * 100 if invested > 0 else 0.0, 2),
                    "kelly_fraction": round(float(pos.get("kelly_fraction", self.kelly_fraction)), 3),
                    "hold_time_s": round(now - entry_ts),
                })
            if pnl > 0:
                self._n_wins     += 1
                self._gross_wins += pnl
                self._trailing_outcomes.append(1)
            elif pnl < 0:
                self._n_losses     += 1
                self._gross_losses += abs(pnl)
                self._trailing_outcomes.append(0)

            # Print resolution block
            ret_pct  = (self.balance - self.starting_balance) / self.starting_balance * 100
            pnl_clr  = _G if pnl >= 0 else _R
            if res_yes == 0.5:
                outcome = (_W + "PUSH " + _X)
            elif res_yes == 1.0:
                outcome = (_G + "YES OK" + _X)
            else:
                outcome = (_R + "NO  X" + _X)
            n_t = self._n_wins + self._n_losses
            pf  = self._gross_wins / self._gross_losses if self._gross_losses > 0 else float("inf")
            sys.stdout.write("\n")
            print(f"+{'-'*64}+")
            print(f"| RESOLVED  {pos.get('slug','?')[:52]:<52} |")
            print(f"| {direction:5s}  invested=${invested:.2f}  payout=${payout:.2f}  "
                  f"PnL={pnl_clr}${pnl:+.2f}{_X}  [{outcome}]")
            print(f"| Balance: {_W}${self.balance:.2f}{_X} ({_G if ret_pct>=0 else _R}{ret_pct:+.1f}%{_X})  "
                  f"Wins:{_G}{self._n_wins}{_X}  Losses:{_R}{self._n_losses}{_X}  "
                  f"PF:{pf:.2f}  Regime:{len(self._recent_resolutions)}/{self.regime_window}")
            print(f"+{'-'*64}+")

            to_close.append(token_id)

        for tid in to_close:
            _closed_pos = self.positions.pop(tid, {})
            _closed_slug = _closed_pos.get("slug", "")
            self._bankroll_at_start.pop(tid, None)
            self._market_allowance.pop(tid, None)
            # Clear per-market step/streak state to prevent cross-market pollution
            for _key in (_closed_slug, tid):
                self._evaluated_steps.pop(_key, None)
                self._signal_streak.pop(_key, None)

        # Update realized balance after settlement — this is the true post-resolution
        # bankroll used by the kill switch (mirrors backtester's peak_bankroll which
        # only updates after market settlement).
        if to_close:
            self._realized_balance = self.balance
            if self._realized_balance > self._peak_realized:
                self._peak_realized = self._realized_balance

    # ── Status line ───────────────────────────────────────────────────────────

    def _status_line(
        self, *,
        yes_price: float, no_price: float,
        pred: float, entropy: float, divergence: float,
        decision: str, regime_rate: float | None, live_ticks: int,
        filter_reason: str = "",
    ) -> None:
        now_str  = datetime.now().strftime("%H:%M:%S")
        ret_pct  = (self.balance - self.starting_balance) / self.starting_balance * 100
        ret_clr  = _G if ret_pct >= 0 else _R
        dd_pct   = (self._peak_realized - self._realized_balance) / max(self._peak_realized, 1e-9) * 100

        # Decision colour
        d_clr = _Y if decision in ("HOLD", "LATE") else (_G if decision == "LONG" else _C)
        d_str = f"{d_clr}{decision:<6}{_X}"

        # Regime label — only shown when regime filter is active
        n_obs = len(self._recent_resolutions)
        if not self.use_regime_filter:
            r_str = f"{_DIM}cnx-align{_X}"  # consensus-alignment filters active instead
        elif regime_rate is None:
            r_str = f"{_DIM}warm({n_obs}/{self.regime_min_obs}){_X}"
        else:
            pct = regime_rate * 100
            if regime_rate > self.regime_yes_threshold:
                r_str = f"{_R}BULL {pct:.0f}%({n_obs}){_X}"
            elif regime_rate < self.regime_no_threshold:
                r_str = f"{_M}BEAR {pct:.0f}%({n_obs}){_X}"
            else:
                r_str = f"{_G}NEU  {pct:.0f}%({n_obs}){_X}"

        # Open positions
        pos_parts = []
        for tid, pos in self.positions.items():
            ys  = float(pos.get("yes_shares", 0))
            ns  = float(pos.get("no_shares",  0))
            lp  = float(pos.get("last_yes_price", 0.5))
            iy  = float(pos.get("invested_yes", 0))
            ino = float(pos.get("invested_no",  0))
            if ys > 0:
                unr = ys * lp - iy
                pos_parts.append(f"L{ys:.0f}({'+' if unr>=0 else ''}{unr:.2f})")
            if ns > 0:
                unr = ns * (1.0 - lp) - ino
                pos_parts.append(f"S{ns:.0f}({'+' if unr>=0 else ''}{unr:.2f})")
        pos_str = " ".join(pos_parts) if pos_parts else "FLAT"

        n_t   = self._n_wins + self._n_losses
        hr    = f"{self._n_wins/n_t*100:.0f}%" if n_t > 0 else "--"
        pf    = f"{self._gross_wins/self._gross_losses:.2f}" if self._gross_losses > 0 else ("∞" if self._gross_wins > 0 else "--")
        rsn   = f"[{filter_reason}]" if filter_reason else ""

        line = (
            f"[{now_str}] "
            f"${self.balance:.2f}{ret_clr}({ret_pct:+.1f}%){_X} DD:{dd_pct:.1f}% | "
            f"YES:{yes_price:.3f} NO:{no_price:.3f} P:{pred:.3f} H:{entropy:.3f} Δ:{divergence:.3f} | "
            f"Sig:{d_str}{rsn} | "
            f"Reg:{r_str} | "
            f"Pos:{pos_str} | "
            f"T:{n_t} W:{self._n_wins} L:{self._n_losses} HR:{hr} PF:{pf} | "
            f"tick:{live_ticks}"
        )
        sys.stdout.write(f"\r\033[K{line}")
        sys.stdout.flush()

    # ── Log ──────────────────────────────────────────────────────────────────

    def _log(self, *, slug, token_id, direction, yes_price, pred, divergence,
             entropy, shares, cost, fee, bal_before, bal_after, regime_rate, dd_k):
        try:
            with self.log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    round(time.time(), 3), slug or "", token_id or "",
                    direction, round(yes_price, 5), round(pred, 5),
                    round(divergence, 5), round(entropy, 5),
                    round(shares, 1), round(cost, 4), round(fee, 6),
                    round(bal_before, 4), round(bal_after, 4),
                    round(regime_rate, 4) if regime_rate is not None else "",
                    round(dd_k, 4),
                ])
        except Exception as exc:
            print(f"\n[Log] {exc}")

    # ── Main loop step ────────────────────────────────────────────────────────

    def step(self) -> None:
        self._resolve_positions()
        self._check_kill_switch()     # after resolve: uses realized balance
        if self._check_session_limits():
            return

        # ── Fetch live features ───────────────────────────────────────────────
        _require_all = self.require_all_data
        if _require_all:
            # Tri-modal time-grid path: returns (grid_array[seq_len, n_feat], price, meta)
            res = get_live_time_grid_features(self.config, seq_len=self.seq_len, scaler=self.scaler)
        else:
            # Legacy tick-buffer path
            res = get_live_features_raw(self.config)

        if res is None:
            return
        if isinstance(res, tuple) and len(res) == 3:
            raw_features, current_price, meta = res
        else:
            raw_features, current_price = res
            meta = None

        if raw_features is None or current_price is None:
            return

        token_id    = meta.get("token_id")    if isinstance(meta, dict) else None
        token_id_no = meta.get("token_id_no") if isinstance(meta, dict) else None
        slug        = meta.get("slug")         if isinstance(meta, dict) else None
        end_ts      = meta.get("end_ts")       if isinstance(meta, dict) else None
        yes_price   = float(meta.get("yes_price", current_price))  if isinstance(meta, dict) else float(current_price)
        no_price    = float(meta.get("no_price",  1.0 - yes_price)) if isinstance(meta, dict) else (1.0 - yes_price)

        # Guard: stale/bad market book
        if abs(yes_price + no_price - 1.0) > 0.10:
            return
        if abs(yes_price - 0.5) < 0.002 and abs(no_price - 0.5) < 0.002:
            return

        # ── Market switch logic ───────────────────────────────────────────────
        def _has_open(tid: str | None) -> bool:
            if not tid:
                return False
            p = self.positions.get(tid)
            return bool(p and (float(p.get("yes_shares", 0)) > 0 or float(p.get("no_shares", 0)) > 0))

        if token_id:
            if self.current_token_id is None:
                self.current_token_id = token_id
                self._market_tick_counts[token_id] = 0
                self._update_regime()  # update at market boundary (matches backtester: regime frozen within a market)
                # Reset evaluated steps and dashboard history for this new market
                self._evaluated_steps[slug or token_id] = set()
                self._position_value_history = []
                self._btc_price_history = []
                self._btc_entry_price = None
                self._diag_slug = slug or token_id or ""
                sys.stdout.write("\n")
                print(f"  [Market] Locked -> {slug or token_id}")
                # Kick off PTB scrape in background on new market
                if slug:
                    start_ptb_scrape(slug, self.config)
            elif token_id != self.current_token_id:
                if _has_open(self.current_token_id):
                    return
                # Print per-market filter diagnostics before switching
                if self._diag_counts["steps"] > 0:
                    _avg_snr = sum(self._diag_snr_vals) / len(self._diag_snr_vals) if self._diag_snr_vals else 0.0
                    _avg_ent = sum(self._diag_ent_vals) / len(self._diag_ent_vals) if self._diag_ent_vals else 0.0
                    _avg_div = sum(self._diag_div_vals) / len(self._diag_div_vals) if self._diag_div_vals else 0.0
                    print(f"  [DIAG] Market {self._diag_slug}: {self._diag_counts['steps']} steps evaluated")
                    print(f"    snr_abstain: {self._diag_counts['snr_abstain']}  |  "
                          f"entropy: {self._diag_counts['entropy']}  |  "
                          f"edge: {self._diag_counts['edge']}  |  "
                          f"consecutive: {self._diag_counts['consecutive']}  |  "
                          f"TRADED: {self._diag_counts['traded']}")
                    print(f"    Avg SNR: {_avg_snr:.2f}  |  Avg entropy: {_avg_ent:.3f}  |  Avg divergence: {_avg_div:.3f}")
                self._diag_counts = {
                    "steps": 0, "snr_abstain": 0, "conviction_floor": 0, "entropy": 0, "edge": 0,
                    "consecutive": 0, "zone": 0, "consensus": 0, "ev_gate": 0, "traded": 0,
                }
                self._diag_snr_vals = []
                self._diag_ent_vals = []
                self._diag_div_vals = []
                # Reset evaluated steps and dashboard history for old/new market
                old_slug = slug or self.current_token_id
                self._evaluated_steps.pop(old_slug, None)
                self.current_token_id = token_id
                self._market_tick_counts[token_id] = 0
                self._update_regime()  # update at market boundary (matches backtester: regime frozen within a market)
                self._evaluated_steps[slug or token_id] = set()
                self._position_value_history = []
                self._btc_price_history = []
                self._btc_entry_price = None
                self._diag_slug = slug or token_id or ""
                sys.stdout.write("\n")
                print(f"  [Market] Switched -> {slug or token_id}")
                # Kick off PTB scrape in background on market switch
                if slug:
                    start_ptb_scrape(slug, self.config)

        # Track every market's last YES price, end_ts, and slug for regime (ALL markets)
        if token_id:
            self._market_last_yes[token_id] = yes_price
            if end_ts is not None:
                self._market_end_ts[token_id] = float(end_ts)
            if slug:
                self._market_slug_by_token[token_id] = slug

        # Update last price for open-position resolution heuristic
        if token_id and token_id in self.positions:
            self.positions[token_id]["last_yes_price"] = yes_price
            self.positions[token_id]["last_no_price"]  = no_price
            self.positions[token_id]["slug"] = slug or ""

        # ── Scale & buffer ────────────────────────────────────────────────────
        self._tick_count += 1
        if token_id:
            self._market_tick_counts[token_id] = self._market_tick_counts.get(token_id, 0) + 1
        live_ticks = self._market_tick_counts.get(token_id or "", 0)

        if _require_all:
            # Time-grid path: raw_features is already a scaled [seq_len, n_feat] array
            # No buffer management needed — the grid is self-contained per market.
            if raw_features.shape[0] < self.seq_len:
                sys.stdout.write(f"\r\033[K  Grid steps {raw_features.shape[0]}/{self.seq_len}")
                sys.stdout.flush()
                return
        else:
            # Legacy path: scale and append single row to rolling buffer
            scaled = self.scaler.transform(raw_features)
            self.buffer.append(scaled[0])
            if len(self.buffer) < self.seq_len:
                sys.stdout.write(f"\r\033[K  Buffering {len(self.buffer)}/{self.seq_len}")
                sys.stdout.flush()
                return

        if live_ticks < self.min_live_ticks:
            sys.stdout.write(f"\r\033[K  Live ticks {live_ticks}/{self.min_live_ticks}")
            sys.stdout.flush()
            return

        now = time.time()

        # ── Time gate: check if we're still in the evaluable window ───────────
        _dur      = float(self.config.raw.get("live", {}).get("market_duration_seconds", 300))
        _grid_ms  = int(self.config.raw.get("training", {}).get("time_grid_seconds", 5)) * 1000
        _max_frac = float(self.config.raw.get("backtest", {}).get("max_eval_tick_fraction", 0.30))
        n_steps_total = 60
        max_eval_step = max(self.seq_len, int(n_steps_total * _max_frac))  # e.g. 18

        if end_ts is not None:
            _frac = (now - (end_ts - _dur)) / _dur
            if _frac > _max_frac or now >= end_ts - 10.0:
                # Still compute a prediction for the status line display
                if _require_all:
                    _disp_x = torch.tensor(raw_features).unsqueeze(0).float().to(self.device)
                else:
                    _disp_x = torch.tensor(np.array(self.buffer)).unsqueeze(0).float().to(self.device)
                with torch.no_grad():
                    _logits = []
                    for _m in self.models:
                        _out = _m(_disp_x)
                        _logit = _out[0] if isinstance(_out, tuple) else _out
                        _logits.append(_logit.float())
                    _avg_logit = torch.stack(_logits).mean(dim=0)
                    _pred = float(torch.sigmoid(_avg_logit / self._platt_a + self._platt_b).item())
                self._last_pred    = _pred
                self._last_entropy = self._entropy(_pred)
                self._last_div     = abs(_pred - yes_price)
                self._status_line(
                    yes_price=yes_price, no_price=no_price,
                    pred=_pred, entropy=self._last_entropy, divergence=self._last_div,
                    decision="LATE", regime_rate=self._rolling_yes_rate(), live_ticks=live_ticks,
                    filter_reason=f"{_frac*100:.0f}%>max",
                )
                return
            # Compute current step in 60-step grid from elapsed time
            _elapsed_ms = (now - (end_ts - _dur)) * 1000
            current_step = int(_elapsed_ms // _grid_ms)
        else:
            current_step = max_eval_step  # fallback: allow all valid_ends

        # ── Position/budget state ─────────────────────────────────────────────
        if token_id and token_id not in self._bankroll_at_start:
            self._bankroll_at_start[token_id] = self.balance
            self._market_allowance[token_id]  = compute_market_allowance(self.balance)
        bankroll_at_start    = self._bankroll_at_start.get(token_id or "", self.balance)
        market_allowance_cap = self._market_allowance.get(
            token_id or "", compute_market_allowance(bankroll_at_start)
        )
        per_trade_cap = market_allowance_cap / 3.0
        max_total_cap = market_allowance_cap

        # ── Regime rate (computed once, used in every step evaluation) ────────
        regime_rate = self._rolling_yes_rate()
        dd_k        = self._dd_kelly_factor()
        reg_disp    = f"{regime_rate*100:.0f}%" if regime_rate is not None else "N/A"

        # ── Wait for PTB scrape before first evaluation step ─────────────────
        # Ensures Price-to-Beat is available for btc_delta baseline correction.
        # Blocks at most ptb_scrape_timeout_seconds (default 12s) on first step.
        if slug and not self._evaluated_steps.get(slug or token_id or "", set()):
            wait_for_ptb(slug, self.config)

        # ── PTB failure guard: block all trading if PTB scrape failed ─────────
        # When PTB fails, btc_delta falls back to Binance vwap[0] as baseline —
        # comparing spot-vs-spot instead of spot-vs-oracle. The signal is corrupted.
        if slug and _PTB_SOURCE.get(slug, "pending") == "failed":
            print(f"[paper_trader] Skipping {slug}: PTB failed — btc_delta baseline corrupted")
            return

        # ── valid_ends loop: evaluate each unevaluated step up to current_step ─
        # Mirrors backtester: np.arange(SEQ_LEN-1, min(max_eval_step, n_ticks))
        # Exclusive upper bound = max_eval_step (NOT max_eval_step+1).
        valid_ends = list(range(self.seq_len - 1, max_eval_step))
        _step_key  = slug or token_id or ""
        evaluated  = self._evaluated_steps.setdefault(_step_key, set())

        _last_pred_val = 0.5
        _last_entropy  = 0.693
        _last_div      = 0.0
        _last_decision = "HOLD"
        _last_reason   = ""

        for step_idx in valid_ends:
            if step_idx > current_step:
                break  # Haven't reached this step yet in real time

            if step_idx in evaluated:
                continue  # Already evaluated on a prior poll

            evaluated.add(step_idx)

            # Get feature window for this step
            step_time_frac = step_idx / n_steps_total

            if _require_all and slug:
                window = get_live_time_grid_at_step(slug, step_idx, self.seq_len)
            else:
                window = np.array(self.buffer) if not _require_all else raw_features

            if window is None:
                # Debug: distinguish cache miss from step out-of-range
                from NN_Poly_bot.live.live_features import _FULL_GRID_CACHE
                _cached = _FULL_GRID_CACHE.get(slug or "")
                if _cached is None:
                    print(f"  [DBG] step={step_idx} — grid cache MISS for {slug} "
                          f"(time-grid not populated yet)")
                else:
                    print(f"  [DBG] step={step_idx} — step out-of-range "
                          f"(cached grid rows={_cached.shape[0]}, seq_len={self.seq_len})")
                continue  # Grid not populated enough for this step yet

            # ── Inference ─────────────────────────────────────────────────────
            from NN_Poly_bot.core.inference import compute_snr
            import numpy as _np_inf
            x = torch.tensor(window).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                _raw_logits: list[float] = []
                model_sizing_factor = 1.0
                for _m in self.models:
                    _out = _m(x)
                    if isinstance(_out, tuple):
                        _logit, _sf = _out
                        model_sizing_factor = float(_sf.float().item())
                    else:
                        _logit = _out
                    _raw_logits.append(float(_logit.float().item()))

                # Equal-weight logit average (matches backtester)
                _avg_logit_val = float(_np_inf.mean(_raw_logits))

                # SNR from raw ensemble logits
                _window_snr = compute_snr(_raw_logits)

                # Meta-learner override
                if self._meta_learner is not None:
                    # Match training: [logits..., yes_price, variance, snr, time_frac, btc_return_30, consensus_margin]
                    _variance = float(_np_inf.var(_raw_logits)) if len(_raw_logits) > 1 else 0.0
                    from NN_Poly_bot.live.live_features import get_vwap_at_step as _get_vwap
                    _vwap_now = _get_vwap(slug or "", step_idx)
                    _vwap_30  = _get_vwap(slug or "", max(0, step_idx - 30))
                    _btc_return_30 = ((_vwap_now - _vwap_30) if (_vwap_now is not None and _vwap_30 is not None) else 0.0)
                    # Use step-specific VWAP for meta-learner features (mirrors backtester)
                    _meta_price = _vwap_now if _vwap_now is not None else yes_price
                    _consensus_margin = 2.0 * abs(_meta_price - 0.5)
                    _meta_in = _np_inf.array(
                        _raw_logits + [_meta_price, _variance, _window_snr, step_time_frac,
                                       _btc_return_30, _consensus_margin],
                        dtype=_np_inf.float32,
                    ).reshape(1, -1)
                    try:
                        pred_value = float(self._meta_learner.predict_proba(_meta_in)[0, 1])
                    except Exception:
                        pred_value = float(torch.sigmoid(torch.tensor(_avg_logit_val / self._platt_a + self._platt_b)).item())
                else:
                    pred_value = float(torch.sigmoid(torch.tensor(_avg_logit_val) / self._temperature).item())

            # ── Optional Binance 5m override ──────────────────────────────────
            if self._binance_5m_bundle is not None:
                from NN_Poly_bot.live.live_features import get_binance_5m_features
                _b5m_win = get_binance_5m_features(
                    step_idx=step_idx,
                    seq_len=self._binance_5m_bundle.seq_len,
                    scaler=self._binance_5m_bundle.scaler,
                )
                if _b5m_win is not None:
                    from NN_Poly_bot.binance_5m.inference_5m import infer_model_a_5m, get_embeddings_5m
                    _b5m_pred = infer_model_a_5m(self._binance_5m_bundle, _b5m_win)
                    if self._model_b_5m_bundle is not None and self._model_b_5m_bundle.is_trained:
                        from NN_Poly_bot.binance_5m.model_b_5m import (
                            build_model_b_5m_input, infer_model_b_5m, extract_poly_5m_ob_features,
                        )
                        from NN_Poly_bot.live.live_features import _POLY_OB_BUFFER
                        _emb = get_embeddings_5m(self._binance_5m_bundle, _b5m_win)
                        _poly_pred = {
                            "pred_yes":  pred_value,
                            "avg_logit": _avg_logit_val,
                            "variance":  float(_np_inf.var(_raw_logits)) if len(_raw_logits) > 1 else 0.0,
                            "snr":       _window_snr,
                            "entropy":   self._entropy(pred_value),
                        }
                        _ob_feats = extract_poly_5m_ob_features(list(_POLY_OB_BUFFER), step_idx)
                        _xb = build_model_b_5m_input(_emb, _b5m_pred, _poly_pred, _ob_feats)
                        _b_prob = infer_model_b_5m(self._model_b_5m_bundle, _xb)
                        if _b_prob is not None:
                            pred_value = _b_prob
                    else:
                        # No Model B: use Binance 5m Model A directly as primary signal.
                        # Mirrors 1h paper trader where Model A is the sole signal — no
                        # blending with the Poly model.
                        pred_value = _b5m_pred["pred_yes"]

            entropy    = self._entropy(pred_value)
            divergence = abs(pred_value - yes_price)
            _last_pred_val = pred_value
            _last_entropy  = entropy
            _last_div      = divergence

            # ── Decision: shared strategy filters (parity with backtester) ─────
            # Use step-specific VWAP as current_price (mirrors backtester's prices_array[tick_idx]).
            # yes_price (live API price) is only used for actual order execution below.
            _step_vwap = get_vwap_at_step(slug or "", step_idx) if (_require_all and slug) else None
            _decision_price = _step_vwap if _step_vwap is not None else yes_price
            streak_state = self._signal_streak.get(token_id or "", {"direction": None, "count": 0})
            dres = decide_trade_action(
                pred_value=pred_value,
                current_price=_decision_price,
                config=self.config,
                params=self.strategy_params,
                streak_direction=streak_state.get("direction"),
                streak_count=int(streak_state.get("count", 0)),
                regime_yes_rate=regime_rate if self.use_regime_filter else None,
                snr=_window_snr,
            )
            final_dres = dres
            trade_yes_price = yes_price  # may update if slippage block executes

            # Diagnostics: track filter reasons and signal values per step
            self._diag_counts["steps"] += 1
            self._diag_snr_vals.append(_window_snr)
            self._diag_ent_vals.append(entropy)
            self._diag_div_vals.append(divergence)
            if dres.decision == "HOLD" and dres.reason in self._diag_counts:
                self._diag_counts[dres.reason] += 1

            # Streak update mirrors backtester: always from the first evaluation (step VWAP + SNR).
            self._signal_streak[token_id or ""] = {
                "direction": dres.streak_direction,
                "count": dres.streak_count,
            }

            # Optional slippage wait + re-eval with latest price.
            # Only runs when first decision was non-HOLD — prevents filtered signals (SNR, entropy,
            # zone, edge) from bypassing filters via the re-eval path.
            if self.slippage_seconds > 0 and dres.decision != "HOLD":
                time.sleep(self.slippage_seconds)
                if _require_all:
                    res2 = get_live_time_grid_features(self.config, seq_len=self.seq_len, scaler=self.scaler)
                else:
                    res2 = get_live_features_raw(self.config)
                if res2 is not None:
                    _, new_price, meta2 = res2 if (isinstance(res2, tuple) and len(res2) == 3) else (*res2, None)
                    if meta2 is not None and meta2.get("token_id") == token_id:
                        trade_yes_price = float(meta2.get("yes_price", new_price))
                        final_dres = decide_trade_action(
                            pred_value=pred_value,
                            current_price=trade_yes_price,
                            config=self.config,
                            params=self.strategy_params,
                            streak_direction=streak_state.get("direction"),
                            streak_count=int(streak_state.get("count", 0)),
                            regime_yes_rate=regime_rate if self.use_regime_filter else None,
                            snr=_window_snr,
                        )

            decision   = final_dres.decision
            entropy    = final_dres.entropy
            divergence = final_dres.divergence
            _last_decision = decision
            _last_reason   = final_dres.reason
            _last_div      = divergence

            if decision == "HOLD":
                continue

            # Winning-side filter: only buy the side the model predicts will win.
            # Prevents "long shot" entries where edge fires but pred is on the losing side
            # (e.g. pred=0.35, YES=0.08 -> edge_yes=0.27 -> LONG, but model says NO wins).
            if decision == "LONG" and pred_value <= 0.5:
                _last_decision = "HOLD"
                _last_reason   = "winning_side"
                continue
            if decision == "SHORT" and pred_value >= 0.5:
                _last_decision = "HOLD"
                _last_reason   = "winning_side"
                continue

            # Min share price filter: only trade if the share being purchased costs >= $0.50.
            # Eliminates long-shot bias — cheap shares (<$0.50) are systematically overpriced
            # by the market so edge signals on them are unreliable.
            if decision == "LONG" and trade_yes_price < 0.50:
                _last_decision = "HOLD"
                _last_reason   = "min_price"
                continue
            if decision == "SHORT" and (1.0 - trade_yes_price) < 0.50:
                _last_decision = "HOLD"
                _last_reason   = "min_price"
                continue

            # Max share price filter: skip if the share costs > $0.90 — reward is too small.
            # At $0.90 the max gain is only $0.10/$0.90 = 11%; not worth the fee drag.
            if decision == "LONG" and trade_yes_price > 0.90:
                _last_decision = "HOLD"
                _last_reason   = "max_price"
                continue
            if decision == "SHORT" and (1.0 - trade_yes_price) > 0.90:
                _last_decision = "HOLD"
                _last_reason   = "max_price"
                continue

            # Fee-aware edge: require divergence > taker_offset + min_effective_edge
            if self.min_effective_edge > 0.0:
                if divergence - self.taker_offset < self.min_effective_edge:
                    _last_decision = "HOLD"
                    _last_reason   = "fee_edge"
                    continue

            # ── Position state for this market ────────────────────────────────
            pos_state          = self.positions.get(token_id, {}) if token_id else {}
            market_trade_count = int(pos_state.get("trade_count", 0))

            if market_trade_count >= self.max_trades_mkt:
                break  # Max trades reached for this market

            invested_yes   = float(pos_state.get("invested_yes", 0.0))
            invested_no    = float(pos_state.get("invested_no",  0.0))
            total_invested = invested_yes + invested_no
            if total_invested >= max_total_cap:
                break  # Total market budget exhausted

            last_trade_ts    = pos_state.get("last_trade_ts")
            yes_shares_exist = float(pos_state.get("yes_shares", 0.0))
            no_shares_exist  = float(pos_state.get("no_shares",  0.0))

            if last_trade_ts is not None and (now - last_trade_ts) < self.trade_cooldown:
                continue  # Trade cooldown not expired yet

            if self.balance <= 0.0:
                break


            # ── LONG: buy YES ─────────────────────────────────────────────────
            if decision == "LONG":
                if no_shares_exist > 0.0:
                    avg_yes_p = invested_yes / max(yes_shares_exist, 1e-9) if yes_shares_exist > 0 else trade_yes_price
                    avg_no_p  = invested_no  / max(no_shares_exist,  1e-9)
                    allow, _ = _should_allow_hedge(
                        avg_yes_price=avg_yes_p, avg_no_price=avg_no_p,
                        confidence=trade_yes_price,  # match backtester: uses market price, not pred
                        hedge_moderate_threshold=self.hedge_mod_thresh,
                        hedge_fractional_allowance=self.hedge_frac_allow,
                    )
                    if not allow:
                        continue

                eff_p, contract_price = compute_effective_probability(
                    decision="LONG",
                    pred_value=pred_value,
                    yes_price=trade_yes_price,
                    edge_threshold_long=self.long_edge_threshold,
                    edge_threshold_short=self.short_edge_threshold,
                    adaptive_kelly=self.adaptive_kelly,
                    kelly_p_cap=self.kelly_p_cap,
                )
                _trade_kelly = scale_kelly_by_conviction(dd_k, pred_value, self.conviction_min_scale, self.conviction_max_scale) if self.use_conviction_scaling else dd_k
                shares = compute_bet_size(
                    p=eff_p, price=contract_price, bankroll=self.balance,
                    bankroll_at_start=bankroll_at_start, kelly_fraction=_trade_kelly,
                    min_bet_dollars=self.min_bet_dollars, min_shares=self.min_shares,
                    share_rounding=self.share_rounding, is_maker=self.is_maker,
                    max_position_fraction=per_trade_cap / max(bankroll_at_start, 1e-9),
                    min_position_fraction=self.min_trade_pos_frac,
                    model_sizing_factor=model_sizing_factor,
                )
                if shares <= 0:
                    continue
                fill = execute_entry_order(
                    side="BUY_YES",
                    price=contract_price,
                    requested_shares=shares,
                    bankroll=self.balance,
                    is_maker=self.is_maker,
                    exec_cfg=self.execution_params,
                    step_seed=int(step_idx),
                )
                if not fill.filled:
                    continue
                fee = fill.fee
                cost = fill.cost

                bal_before = self.balance
                self.balance -= fill.cost
                if token_id:
                    pos = self.positions.setdefault(token_id, {
                        "end_ts": end_ts, "yes_shares": 0.0, "no_shares": 0.0,
                        "last_yes_price": trade_yes_price, "last_trade_ts": None,
                        "trade_count": 0, "invested_yes": 0.0, "invested_no": 0.0, "slug": slug or "",
                        "entry_ts": now, "entry_price": trade_yes_price, "kelly_fraction": _trade_kelly,
                    })
                    pos["end_ts"] = end_ts; pos["last_yes_price"] = trade_yes_price
                    pos["last_trade_ts"] = now; pos["slug"] = slug or ""
                    pos["yes_shares"]   += fill.filled_shares
                    pos["invested_yes"] += fill.cost  # includes fee — true cost basis for correct PF
                    pos["trade_count"]   = pos.get("trade_count", 0) + 1
                self._diag_counts["traded"] += 1

                self._log(slug=slug, token_id=token_id, direction=1, yes_price=trade_yes_price,
                          pred=pred_value, divergence=divergence, entropy=entropy,
                          shares=fill.filled_shares, cost=cost, fee=fee, bal_before=bal_before,
                          bal_after=self.balance, regime_rate=regime_rate, dd_k=dd_k)
                self._hour_trade_deque.append(time.time())
                sys.stdout.write("\n")
                print(f"  {_G}▲ LONG {_X}  {fill.filled_shares:.1f} YES @ ${fill.executed_price:.4f}  "
                      f"step={step_idx}  fee=${fee:.4f}  cost=${cost:.2f}  bal=${self.balance:.2f}  "
                      f"P(YES)={pred_value:.4f}  H={entropy:.3f}  Δ={divergence:.3f}  "
                      f"regime={reg_disp}  Kelly={dd_k:.3f}")

            # ── SHORT: buy NO ─────────────────────────────────────────────────
            elif decision == "SHORT":
                no_price_trade = max(0.0, 1.0 - trade_yes_price)

                if yes_shares_exist > 0.0:
                    avg_yes_p = invested_yes / max(yes_shares_exist, 1e-9)
                    avg_no_p  = invested_no  / max(no_shares_exist,  1e-9) if no_shares_exist > 0 else no_price_trade
                    allow, _ = _should_allow_hedge(
                        avg_yes_price=avg_yes_p, avg_no_price=avg_no_p,
                        confidence=no_price_trade,
                        hedge_moderate_threshold=self.hedge_mod_thresh,
                        hedge_fractional_allowance=self.hedge_frac_allow,
                    )
                    if not allow:
                        continue

                eff_p, contract_price = compute_effective_probability(
                    decision="SHORT",
                    pred_value=pred_value,
                    yes_price=trade_yes_price,
                    edge_threshold_long=self.long_edge_threshold,
                    edge_threshold_short=self.short_edge_threshold,
                    adaptive_kelly=self.adaptive_kelly,
                    kelly_p_cap=self.kelly_p_cap,
                )
                _trade_kelly = scale_kelly_by_conviction(dd_k, pred_value, self.conviction_min_scale, self.conviction_max_scale) if self.use_conviction_scaling else dd_k
                shares = compute_bet_size(
                    p=eff_p, price=contract_price, bankroll=self.balance,
                    bankroll_at_start=bankroll_at_start, kelly_fraction=_trade_kelly,
                    min_bet_dollars=self.min_bet_dollars, min_shares=self.min_shares,
                    share_rounding=self.share_rounding, is_maker=self.is_maker,
                    max_position_fraction=per_trade_cap / max(bankroll_at_start, 1e-9),
                    min_position_fraction=self.min_trade_pos_frac,
                    model_sizing_factor=model_sizing_factor,
                )
                if shares <= 0:
                    continue
                fill = execute_entry_order(
                    side="BUY_NO",
                    price=contract_price,
                    requested_shares=shares,
                    bankroll=self.balance,
                    is_maker=self.is_maker,
                    exec_cfg=self.execution_params,
                    step_seed=int(step_idx),
                )
                if not fill.filled:
                    continue
                fee = fill.fee
                cost = fill.cost

                bal_before = self.balance
                self.balance -= fill.cost
                if token_id:
                    pos = self.positions.setdefault(token_id, {
                        "end_ts": end_ts, "yes_shares": 0.0, "no_shares": 0.0,
                        "last_yes_price": trade_yes_price, "last_trade_ts": None,
                        "trade_count": 0, "invested_yes": 0.0, "invested_no": 0.0, "slug": slug or "",
                        "entry_ts": now, "entry_price": 1.0 - trade_yes_price, "kelly_fraction": _trade_kelly,
                    })
                    pos["end_ts"] = end_ts; pos["last_yes_price"] = trade_yes_price
                    pos["last_trade_ts"] = now; pos["slug"] = slug or ""
                    pos["no_shares"]   += fill.filled_shares
                    pos["invested_no"] += fill.cost  # includes fee — true cost basis for correct PF
                    pos["trade_count"]  = pos.get("trade_count", 0) + 1
                self._diag_counts["traded"] += 1

                self._log(slug=slug, token_id=token_id_no or token_id, direction=-1,
                          yes_price=trade_yes_price, pred=pred_value, divergence=divergence, entropy=entropy,
                          shares=fill.filled_shares, cost=cost, fee=fee, bal_before=bal_before,
                          bal_after=self.balance, regime_rate=regime_rate, dd_k=dd_k)
                self._hour_trade_deque.append(time.time())
                sys.stdout.write("\n")
                print(f"  {_C}▼ SHORT{_X}  {fill.filled_shares:.1f} NO  @ ${fill.executed_price:.4f}  "
                      f"step={step_idx}  fee=${fee:.4f}  cost=${cost:.2f}  bal=${self.balance:.2f}  "
                      f"P(YES)={pred_value:.4f}  H={entropy:.3f}  Δ={divergence:.3f}  "
                      f"regime={reg_disp}  Kelly={dd_k:.3f}")

        # ── Update last known state for status line ────────────────────────────
        self._last_pred    = _last_pred_val
        self._last_entropy = _last_entropy
        self._last_div     = _last_div

        # Show status line with most recent signal state
        self._status_line(
            yes_price=yes_price, no_price=no_price,
            pred=_last_pred_val, entropy=_last_entropy, divergence=_last_div,
            decision=_last_decision, regime_rate=regime_rate, live_ticks=live_ticks,
            filter_reason=_last_reason,
        )

        # ── Dashboard state update ─────────────────────────────────────────────
        if self._state_writer is not None:
            _btc = get_latest_btc_price()
            _now_ts = time.time()
            if _btc is not None:
                self._btc_price_history.append({"ts": _now_ts, "price": round(_btc, 2)})
            _pos_value = 0.0
            _pos_invested = 0.0
            _open_positions = []
            for _tid, _pos in self.positions.items():
                _ys = float(_pos.get("yes_shares", 0.0))
                _ns = float(_pos.get("no_shares", 0.0))
                _iy = float(_pos.get("invested_yes", 0.0))
                _in = float(_pos.get("invested_no", 0.0))
                _lp = float(_pos.get("last_yes_price", yes_price))
                _val = _ys * _lp + _ns * (1.0 - _lp)
                _inv = _iy + _in
                _pos_value += _val
                _pos_invested += _inv
                if _ys > 0 or _ns > 0:
                    _dir = "LONG" if _ys >= _ns else "SHORT"
                    _ep = (_iy / max(_ys, 1e-9)) if _dir == "LONG" else (_in / max(_ns, 1e-9))
                    _cur = _lp if _dir == "LONG" else (1.0 - _lp)
                    _pnl = _val - _inv
                    _open_positions.append({
                        "direction": _dir, "yes_shares": round(_ys, 2), "no_shares": round(_ns, 2),
                        "invested": round(_inv, 4), "current_value": round(_val, 4),
                        "entry_price": round(_ep, 4), "current_price": round(_cur, 4),
                        "pnl": round(_pnl, 4), "pnl_pct": round(_pnl / _inv * 100 if _inv > 0 else 0.0, 2),
                    })
                    if self._btc_entry_price is None and _btc is not None:
                        self._btc_entry_price = _btc
            if _pos_value > 0 or _pos_invested > 0:
                self._position_value_history.append({
                    "ts": _now_ts, "value": round(_pos_value, 4), "invested": round(_pos_invested, 4),
                })
            _cur_market = None
            if slug:
                _cur_market = self._state_writer.build_market_state(
                    slug=slug, end_ts=end_ts, yes_price=yes_price,
                    btc_price=_btc, btc_entry_price=self._btc_entry_price,
                    position_history=self._position_value_history[-200:],
                    btc_history=self._btc_price_history[-200:],
                    open_positions=_open_positions,
                )
            _n_t = self._n_wins + self._n_losses
            _pf = self._gross_wins / self._gross_losses if self._gross_losses > 0 else 0.0
            _dd = (self._peak_realized - self._realized_balance) / max(self._peak_realized, 1e-9) * 100
            self._state_writer.update(
                balance=self.balance, peak_balance=self._peak_balance,
                current_market=_cur_market,
                session_stats={
                    "n_trades": _n_t, "n_wins": self._n_wins, "n_losses": self._n_losses,
                    "profit_factor": round(_pf, 3), "drawdown_pct": round(-_dd, 2),
                    "tick_count": self._tick_count,
                },
                model_info={
                    "ensemble_size": len(self.models),
                    "meta_learner_edge_estimate": None,
                    "abstention_threshold": self.strategy_params.snr_threshold,
                    "current_temperature": round(self._temperature, 4),
                },
            )

    # ── Session summary ───────────────────────────────────────────────────────

    def print_session_summary(self) -> None:
        elapsed = time.time() - self._session_start
        n_t     = self._n_wins + self._n_losses
        ret_pct = (self.balance - self.starting_balance) / self.starting_balance * 100
        pf      = self._gross_wins / self._gross_losses if self._gross_losses > 0 else float("inf")
        hr      = self._n_wins / n_t * 100 if n_t > 0 else 0.0
        w       = 66
        print(f"\n{'='*w}")
        print(f"{'SESSION SUMMARY':^{w}}")
        print(f"{'='*w}")
        print(f"  Duration   {elapsed/60:.1f} min  |  Ticks: {self._tick_count}")
        print(f"  Balance    ${self.balance:.2f}  (started ${self.starting_balance:.2f})")
        ret_c = _G if ret_pct >= 0 else _R
        print(f"  Return     {ret_c}{ret_pct:+.2f}%{_X}  |  Peak: ${self._peak_balance:.2f}")
        dd_pct = (self._peak_realized - self._realized_balance) / max(self._peak_realized, 1e-9) * 100
        print(f"  Max DD     {dd_pct:.1f}% from peak")
        print(f"  Trades     {n_t}  |  Wins: {_G}{self._n_wins}{_X}  Losses: {_R}{self._n_losses}{_X}")
        print(f"  Hit Rate   {hr:.1f}%  |  Profit Factor: {pf:.3f}")
        print(f"  Gross W    ${self._gross_wins:.2f}  |  Gross L: ${self._gross_losses:.2f}")
        if self._completed_trades:
            print(f"\n  Last trades (most recent first):")
            for t in reversed(self._completed_trades[-8:]):
                c = _G if t["pnl"] >= 0 else _R
                res = "YES" if t["res_yes"] == 1.0 else "NO "
                print(f"    {t['direction']:5s}  {t['slug'][:38]:<38}  "
                      f"[{res}]  pnl={c}${t['pnl']:+.2f}{_X}")
        print(f"\n  Consensus   LONG>=YES{self.long_yes_min:.2f}  SHORT<=YES{self.short_yes_max:.2f}  "
              f"(trend-following only, contrarian blocked)")
        if self.use_regime_filter:
            yrate = self._rolling_yes_rate()
            rstr  = f"{yrate*100:.1f}%" if yrate is not None else f"need {self.regime_min_obs - len(self._recent_resolutions)} more"
            n_obs   = len(self._regimed_markets)
            n_total = len(self._market_end_ts)
            print(f"  Regime      {len(self._recent_resolutions)}/{self.regime_window} window  "
                  f"|  Rolling YES%: {rstr}")
            print(f"  Markets obs {n_obs} resolved  |  {n_total} total seen")
        print(f"  Log        {self.log_path}")
        print("=" * w)


# ── Entry point ───────────────────────────────────────────────────────────────

def run_live(config: Config) -> None:
    trader        = PaperTrader(config)
    poll_interval = float(config.raw.get("live", {}).get("poll_interval_seconds", 0.1))
    print(f"\n  Polling every {poll_interval:.2f}s  ─  Ctrl+C to stop\n")
    try:
        while True:
            trader.step()
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        trader._resolve_positions()
        if trader._state_writer is not None:
            trader._state_writer.cleanup()
        trader.print_session_summary()


if __name__ == "__main__":
    from NN_Poly_bot.config.env import load_config
    run_live(load_config())
