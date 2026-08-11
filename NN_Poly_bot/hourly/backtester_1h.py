"""
hourly/backtester_1h.py — Backtesting for the 1-hour BTC prediction system.

Usage:
    python -m NN_Poly_bot.hourly.backtester_1h [--artifacts-dir PATH]

Backtest runs only on Polymarket 1h markets (~267 markets in logs/btc_1h_logs/).
For each market:
  1. Load Poly ticks + OB from logs/btc_1h_logs/
  2. Find matching Binance 1h file from config.hourly.data_dir
  3. Build 120-step Binance feature grid, scale with model_a_scaler
  4. Run Model A inference at each eval step (up to max_eval_tick_fraction)
  5. Apply full strategy_engine filter cascade
  6. Size with Kelly (risk_engine) + execution_model slippage
  7. Settle from market_summaries.json

Reuses (architecture-agnostic):
    core/strategy_engine.py  — decide_trade_action(), StrategyParams
    core/risk_engine.py      — Kelly sizing, drawdown guards
    core/execution_model.py  — slippage/partial fill simulation
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import load_config, Config
from NN_Poly_bot.core.strategy_engine import StrategyParams, decide_trade_action
from NN_Poly_bot.core.risk_engine import (
    compute_dd_kelly, compute_effective_probability,
    compute_bet_size, scale_kelly_by_conviction,
    compute_market_allowance,
)
from NN_Poly_bot.core.execution_model import ExecutionParams, execute_entry_order, settle_market_position
from NN_Poly_bot.hourly.feature_eng_1h import build_feature_grid, N_STEPS, FEATURE_COLUMNS
from NN_Poly_bot.hourly.data_loader_1h import load_binance_1h_file, slug_to_unix_ts, GRID_MS
from NN_Poly_bot.hourly.poly_1h_loader import (
    load_poly_1h_ticks, load_poly_1h_ob, load_market_summaries_1h,
    get_all_poly_1h_slugs, find_binance_file_for_slug,
    poly_1h_slug_to_unix_ts,
)
from NN_Poly_bot.hourly.inference_1h import ModelABundle, infer_model_a
from NN_Poly_bot.data.preprocess import resample_poly_ticks_to_grid, resample_ob_to_grid


# ── Defaults mirroring existing backtest config ────────────────────────────────
TAKER_FEE: float = 0.02


@dataclass
class BacktestResult1h:
    equity_curve:  list[float]
    trades:        list[dict]
    n_markets:     int
    n_trades:      int
    hit_rate:      float
    profit_factor: float
    sharpe:        float
    final_balance: float
    starting_balance: float


def _compute_pf_sharpe(pnl_list: list[float]) -> tuple[float, float]:
    if not pnl_list:
        return 0.0, 0.0
    wins  = [p for p in pnl_list if p > 0]
    losses= [abs(p) for p in pnl_list if p < 0]
    pf    = sum(wins) / max(sum(losses), 1e-9) if losses else float("inf")
    arr   = np.array(pnl_list)
    sharpe= float(arr.mean() / (arr.std() + 1e-9)) * np.sqrt(len(pnl_list))
    return pf, sharpe


def _build_strategy_params(config: Config) -> StrategyParams:
    bt = config.raw.get("backtest", {})
    return StrategyParams(
        target_type="resolution",
        is_maker=False,
        enforce_zone=bool(bt.get("enforce_price_zone", True)),
        sym_zone_min=float(bt.get("symmetric_zone_min", 0.15)),
        sym_zone_max=float(bt.get("symmetric_zone_max", 0.85)),
        edge_threshold=float(bt.get("edge_threshold", 0.02)),
        long_edge_threshold=float(bt.get("long_edge_threshold", 0.02)),
        short_edge_threshold=float(bt.get("short_edge_threshold", 0.02)),
        max_divergence=float(bt.get("max_divergence_threshold", 0.22)),
        entropy_threshold=float(bt.get("entropy_threshold", 0.69)),
        long_entropy_threshold=float(bt.get("long_entropy_threshold", 0.69)),
        long_yes_min=float(bt.get("long_yes_min", 0.0)),
        short_yes_max=float(bt.get("short_yes_max", 1.0)),
        allow_long=bool(bt.get("allow_long", True)),
        allow_short=bool(bt.get("allow_short", True)),
        consec_required=int(bt.get("consecutive_signals_required", 1)),
        use_regime_filter=False,
        regime_yes_threshold=float(bt.get("regime_yes_threshold", 0.60)),
        regime_no_threshold=float(bt.get("regime_no_threshold", 0.40)),
        snr_threshold=float(bt.get("snr_abstention_threshold", 0.0)),
        breakeven_margin=float(bt.get("breakeven_margin", 0.0)),
        conviction_floor=float(bt.get("conviction_floor", 0.02)),
    )


def _build_exec_params(config: Config) -> ExecutionParams:
    em = config.raw.get("backtest", {}).get("execution_model", {})
    return ExecutionParams(
        mode=em.get("mode", "realistic"),
        latency_ms_mean=float(em.get("latency_ms_mean", 120.0)),
        latency_ms_std=float(em.get("latency_ms_std", 40.0)),
        partial_fill_enabled=bool(em.get("partial_fill_enabled", True)),
        partial_fill_min_ratio=float(em.get("partial_fill_min_ratio", 0.65)),
        slippage_bps_mean=float(em.get("slippage_bps_mean", 1.5)),
        slippage_bps_std=float(em.get("slippage_bps_std", 1.0)),
        max_slippage_bps=float(em.get("max_slippage_bps", 8.0)),
        seed=int(em.get("seed", 42)),
    )


def run_backtest_1h(
    bundle: ModelABundle,
    config: Config,
    starting_balance: float = 100.0,
    max_eval_tick_fraction: float = 0.55,
    seq_len: int = 48,
    verbose: bool = True,
) -> BacktestResult1h:
    """Run backtest on all available Polymarket 1h markets."""
    h_cfg       = config.raw.get("hourly", {})
    binance_dir = Path(h_cfg.get("data_dir", "E:/btc_binance_1h_ticks/json_data"))
    poly_root   = config.logs_root / "btc_1h_logs"
    full_ticks_dir = poly_root / "full_ticks"
    ob_dir         = poly_root / "order_books"

    summaries    = load_market_summaries_1h(poly_root)
    all_slugs    = get_all_poly_1h_slugs(full_ticks_dir)
    strategy_p   = _build_strategy_params(config)
    exec_p       = _build_exec_params(config)
    bt           = config.raw.get("backtest", {})

    kelly_frac       = float(bt.get("kelly_fraction", 0.20))
    max_pos_frac     = float(bt.get("max_position_fraction", 0.09))
    per_trade_frac   = float(bt.get("per_trade_position_fraction", 0.03))
    min_bet_dollars  = float(bt.get("min_bet_dollars", 1.0))
    min_shares       = float(bt.get("min_shares", 5.0))
    share_rounding   = float(bt.get("share_rounding", 0.1))
    kelly_p_cap      = float(bt.get("kelly_p_cap", 0.85))
    dd_reduce        = float(bt.get("dd_reduce_threshold", 0.05))
    dd_hard          = float(bt.get("dd_hard_threshold", 0.10))
    max_trades       = int(bt.get("max_trades_per_market", 3))

    use_conviction   = bool(bt.get("use_conviction_scaling", True))
    conv_min         = float(bt.get("conviction_min_scale", 0.5))
    conv_max         = float(bt.get("conviction_max_scale", 1.2))

    balance          = starting_balance
    peak_balance     = starting_balance
    equity_curve     = [balance]
    trades_log: list[dict] = []
    pnl_list:   list[float] = []

    n_ok = 0
    n_skip = 0

    # ── Phase 0: Model vs Market diagnostic ───────────────────────────────────
    diag_total               = 0
    diag_model_correct       = 0
    diag_market_correct      = 0
    diag_disagree            = 0
    diag_disagree_model_wins = 0

    # ── Phase 3: Agreement filter config ──────────────────────────────────────
    h_strat            = h_cfg.get("strategy", {})
    agreement_mode     = h_strat.get("mode", "contrarian") == "agreement"
    agreement_min_conf = float(h_strat.get("model_min_confidence", 0.10))
    agreement_mkt_zone = h_strat.get("market_zone", [0.30, 0.70])

    for slug in all_slugs:
        if slug not in summaries:
            n_skip += 1
            continue
        summary = summaries[slug]
        winner  = summary.get("winner", "").lower()
        if winner not in ("yes", "no"):
            n_skip += 1
            continue

        resolution_yes = (winner == "yes")

        # Find matching Binance file
        binance_path = find_binance_file_for_slug(slug, binance_dir)
        if binance_path is None:
            n_skip += 1
            if verbose:
                print(f"  [skip] {slug}: no Binance file found")
            continue

        # Load and process data
        try:
            file_data   = load_binance_1h_file(binance_path)
            btc_ticks   = file_data["ticks"]
            unix_ts     = slug_to_unix_ts(binance_path.stem) or 0
            features    = build_feature_grid(btc_ticks, unix_ts=unix_ts)  # [120, 40]

            # Scale features
            if bundle.scaler is not None:
                flat    = features.reshape(-1, features.shape[-1])
                scaled  = bundle.scaler.transform(flat).reshape(features.shape)
                features = scaled.astype(np.float32)

            poly_ticks = load_poly_1h_ticks(full_ticks_dir, slug)
            ob_records = load_poly_1h_ob(ob_dir, slug)
        except Exception as e:
            n_skip += 1
            if verbose:
                print(f"  [skip] {slug}: {e}")
            continue

        # Build poly price grid aligned to Binance grid (1h = 3600s / 10s bins = 360 steps)
        MARKET_MS = 3_600_000
        poly_grid = resample_poly_ticks_to_grid(poly_ticks, grid_ms=GRID_MS, n_steps=N_STEPS)

        market_allowance = compute_market_allowance(balance, max_pos_frac)
        market_pnl       = 0.0
        market_trades    = 0
        consecutive_dir  = None
        consecutive_count= 0

        max_eval_step = int(max_eval_tick_fraction * N_STEPS)

        for step in range(seq_len, max_eval_step):
            if market_trades >= max_trades:
                break

            # Get current Poly price from grid
            current_yes = float(poly_grid["poly_close"].iloc[step] if step < len(poly_grid) else 0.5)
            if current_yes <= 0.05 or current_yes >= 0.95:
                continue

            # Build feature window
            win = features[max(0, step - seq_len): step]
            if win.shape[0] < seq_len:
                pad  = np.zeros((seq_len - win.shape[0], win.shape[1]), dtype=np.float32)
                win  = np.concatenate([pad, win], axis=0)

            # Run inference
            result = infer_model_a(bundle, win)
            pred   = result["pred_yes"]

            # Phase 0: track model vs market accuracy at each eval step
            diag_total += 1
            diag_model_correct       += int((pred > 0.5) == resolution_yes)
            diag_market_correct      += int((current_yes > 0.5) == resolution_yes)
            if (pred > 0.5) != (current_yes > 0.5):
                diag_disagree            += 1
                diag_disagree_model_wins += int((pred > 0.5) == resolution_yes)

            entropy= result["entropy"]
            snr    = result["snr"]
            variance = result["variance"]

            time_elapsed_frac = step / N_STEPS

            # Strategy decision
            decision_result = decide_trade_action(
                pred_value=pred,
                current_price=current_yes,
                config=config,
                params=strategy_p,
                streak_direction=consecutive_dir,
                streak_count=consecutive_count,
                snr=snr,
            )
            action = decision_result.decision

            # Phase 3: Agreement filter — trade WITH market only when model agrees
            if agreement_mode and action != "HOLD":
                _model_up  = pred > 0.5
                _market_up = current_yes > 0.5
                if _model_up != _market_up:
                    action = "HOLD"
                elif abs(pred - 0.5) < agreement_min_conf:
                    action = "HOLD"
                elif current_yes < agreement_mkt_zone[0] or current_yes > agreement_mkt_zone[1]:
                    action = "HOLD"

            if action == "HOLD":
                continue

            # Position sizing
            is_long = (action == "LONG")

            # DD-adjusted Kelly fraction
            dd_kelly = compute_dd_kelly(
                kelly_fraction=kelly_frac,
                use_drawdown_guard=True,
                peak_bankroll=peak_balance,
                bankroll=balance,
                dd_reduce_threshold=dd_reduce,
                dd_hard_threshold=dd_hard,
            )

            if use_conviction:
                dd_kelly = scale_kelly_by_conviction(
                    dd_kelly, pred, min_scale=conv_min, max_scale=conv_max
                )

            eff_p, bet_price = compute_effective_probability(
                decision=action,
                pred_value=pred,
                yes_price=current_yes,
                edge_threshold_long=strategy_p.long_edge_threshold,
                edge_threshold_short=strategy_p.short_edge_threshold,
                adaptive_kelly=True,
                kelly_p_cap=kelly_p_cap,
            )

            shares = compute_bet_size(
                p=eff_p,
                price=bet_price,
                bankroll=balance,
                bankroll_at_start=balance,
                kelly_fraction=dd_kelly,
                max_position_fraction=per_trade_frac,
                min_bet_dollars=min_bet_dollars,
                min_shares=min_shares,
                share_rounding=share_rounding,
            )

            if shares <= 0.0:
                continue

            # Execute (simplified for backtesting — taker price with slippage)
            entry_price = bet_price + np.random.normal(0, 0.003) * bet_price
            entry_price = max(0.01, min(0.99, entry_price))
            cost        = shares * entry_price

            if cost > balance:
                shares = balance * 0.95 / entry_price
                cost   = shares * entry_price

            # Settle
            if is_long:
                won     = resolution_yes
                payout  = shares * 1.0 if won else 0.0
                pnl     = payout - cost
            else:
                won     = not resolution_yes
                payout  = shares * 1.0 if won else 0.0
                pnl     = payout - cost

            balance      += pnl
            market_pnl   += pnl
            market_trades+= 1
            pnl_list.append(pnl)

            if balance > peak_balance:
                peak_balance = balance

            trades_log.append({
                "slug":         slug,
                "step":         step,
                "action":       action,
                "pred_yes":     pred,
                "entry_price":  entry_price,
                "shares":       shares,
                "cost":         cost,
                "pnl":          pnl,
                "won":          won,
                "balance":      balance,
            })

            # Update streak tracking
            if consecutive_dir == action:
                consecutive_count += 1
            else:
                consecutive_dir   = action
                consecutive_count = 1

        equity_curve.append(balance)
        n_ok += 1

        if verbose and n_ok % 50 == 0:
            print(f"  [backtest_1h] {n_ok} markets | balance={balance:.2f} | trades={len(trades_log)}")

    # Summary stats
    n_wins   = sum(1 for t in trades_log if t["won"])
    n_trades = len(trades_log)
    hit_rate = n_wins / n_trades if n_trades else 0.0
    pf, sharpe = _compute_pf_sharpe(pnl_list)

    if verbose:
        print(f"\n[backtest_1h] Markets: ok={n_ok} skip={n_skip}")
        print(f"[backtest_1h] Trades: {n_trades} | Hit: {hit_rate:.3f} | PF: {pf:.3f} | Sharpe: {sharpe:.3f}")
        print(f"[backtest_1h] Balance: {starting_balance:.2f} -> {balance:.2f}")

        # ── Phase 0: Diagnostic summary ────────────────────────────────────────
        _denom_diag  = max(diag_total, 1)
        _denom_dis   = max(diag_disagree, 1)
        model_acc    = diag_model_correct / _denom_diag
        market_acc   = diag_market_correct / _denom_diag
        edge         = model_acc - market_acc
        dis_model_wr = diag_disagree_model_wins / _denom_dis
        print(f"\n[diagnostic] Evaluation points:           {diag_total}")
        print(f"[diagnostic] Model accuracy:               {model_acc:.3f}")
        print(f"[diagnostic] Market accuracy:              {market_acc:.3f}")
        print(f"[diagnostic] Edge (model - market):        {edge:+.3f}")
        print(f"[diagnostic] Disagreements:                {diag_disagree}/{diag_total}")
        print(f"[diagnostic] Model win rate when disagree: {dis_model_wr:.3f}")
        if edge <= 0:
            print("[diagnostic] WARNING: model has no independent edge over market price")
        else:
            print(f"[diagnostic] Model has POSITIVE edge: +{edge:.3f}")

    return BacktestResult1h(
        equity_curve=equity_curve,
        trades=trades_log,
        n_markets=n_ok,
        n_trades=n_trades,
        hit_rate=hit_rate,
        profit_factor=pf,
        sharpe=sharpe,
        final_balance=balance,
        starting_balance=starting_balance,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--starting-balance", type=float, default=100.0)
    args = parser.parse_args()

    config = load_config()
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else config.artifacts_root / "hourly"

    if not artifacts_dir.exists():
        print(f"[backtester_1h] Artifacts not found: {artifacts_dir}")
        print("Run: python -m NN_Poly_bot.hourly.train_model_a first.")
        raise SystemExit(1)

    from NN_Poly_bot.hourly.inference_1h import load_model_a_bundle
    bundle = load_model_a_bundle(artifacts_dir)

    result = run_backtest_1h(bundle=bundle, config=config, starting_balance=args.starting_balance)

    print(f"\n=== Backtest Summary ===")
    print(f"Markets:  {result.n_markets}")
    print(f"Trades:   {result.n_trades}")
    print(f"Hit rate: {result.hit_rate:.3f}")
    print(f"PF:       {result.profit_factor:.3f}")
    print(f"Sharpe:   {result.sharpe:.3f}")
    print(f"Return:   {(result.final_balance/result.starting_balance - 1)*100:.1f}%")
