"""
diagnostic.py — Price-adjusted performance analysis and model calibration check.

Run this script BEFORE trusting any NN-based trades at midpoint prices.
It answers two questions:
  1. Does the model have EV-positive edge at each price bucket?
  2. Is the model well-calibrated (does P=0.65 mean actual win rate ~65%)?

Usage:
    python -m NN_Poly_bot.analysis.diagnostic

Output:
  - Per-price-bucket table: trade count, hit rate, breakeven, net edge
  - Calibration summary: average prediction vs actual win rate per confidence bin
  - Oracle lag backtest: accuracy by |btc_delta| bucket

Requires: model artifacts + logs/btc_5m_logs/ data. Run after training.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running as script or module
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.backtesting.backtester import run_backtest


# ---------------------------------------------------------------------------
# Price-bucket analysis
# ---------------------------------------------------------------------------

PRICE_BUCKETS = [
    (0.10, 0.30, "LOW-NO  (0.10-0.30)"),
    (0.30, 0.45, "LOW     (0.30-0.45)"),
    (0.45, 0.50, "MID-LOW (0.45-0.50)"),
    (0.50, 0.55, "MID-HI  (0.50-0.55)"),
    (0.55, 0.65, "HIGH    (0.55-0.65)"),
    (0.65, 0.80, "V-HIGH  (0.65-0.80)"),
    (0.80, 0.90, "EXTREME (0.80-0.90)"),
]

PRED_BINS = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 1.00]


def _breakeven_at_price(price: float, is_maker: bool = False) -> float:
    """Minimum accuracy needed to break even at this entry price."""
    if is_maker:
        return price  # no fee
    fee = max(0.0001, round(1.0 * 0.25 * ((price * (1.0 - price)) ** 2), 4))
    return price + fee


def analyze_trades(trades_df: pd.DataFrame) -> None:
    """Print price-bucket and calibration tables from backtest trades."""
    if trades_df.empty:
        print("[diagnostic] No trades to analyze.")
        return

    # Normalize column names
    required = {"entry_price", "pred_value", "resolved_yes"}
    if not required.issubset(trades_df.columns):
        print(f"[diagnostic] Missing columns: {required - set(trades_df.columns)}")
        print(f"  Available: {list(trades_df.columns)}")
        return

    trades_df = trades_df.copy()
    trades_df["breakeven"] = trades_df["entry_price"].apply(_breakeven_at_price)
    trades_df["won"] = trades_df["resolved_yes"].astype(float)

    print("\n" + "=" * 72)
    print("PRICE-BUCKET ANALYSIS")
    print("=" * 72)
    print(f"{'Bucket':<24} {'N':>5} {'HitRate':>8} {'Breakeven':>10} {'NetEdge':>9} {'AvgPred':>8}")
    print("-" * 72)

    for lo, hi, label in PRICE_BUCKETS:
        mask = (trades_df["entry_price"] >= lo) & (trades_df["entry_price"] < hi)
        subset = trades_df[mask]
        n = len(subset)
        if n == 0:
            print(f"  {label:<22} {'---':>5}")
            continue
        hit_rate   = subset["won"].mean()
        avg_be     = subset["breakeven"].mean()
        net_edge   = hit_rate - avg_be
        avg_pred   = subset["pred_value"].mean()
        edge_str   = f"+{net_edge*100:.1f}%" if net_edge >= 0 else f"{net_edge*100:.1f}%"
        print(f"  {label:<22} {n:>5}  {hit_rate*100:>7.1f}%  {avg_be*100:>9.1f}%  {edge_str:>8}  {avg_pred*100:>7.1f}%")

    print()
    overall_hit  = trades_df["won"].mean()
    overall_be   = trades_df["breakeven"].mean()
    overall_edge = overall_hit - overall_be
    print(f"  {'OVERALL':<22} {len(trades_df):>5}  {overall_hit*100:>7.1f}%  {overall_be*100:>9.1f}%  "
          f"  {(overall_edge*100):+.1f}%")

    # ---------------------------------------------------------------------------
    # Calibration analysis
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("CALIBRATION ANALYSIS (prediction confidence vs actual win rate)")
    print("=" * 72)
    print(f"{'Pred bin':<18} {'N':>5} {'AvgPred':>8} {'ActualWin':>10} {'CalibErr':>10}")
    print("-" * 72)

    for i in range(len(PRED_BINS) - 1):
        lo_p, hi_p = PRED_BINS[i], PRED_BINS[i + 1]
        mask = (trades_df["pred_value"] >= lo_p) & (trades_df["pred_value"] < hi_p)
        subset = trades_df[mask]
        n = len(subset)
        if n == 0:
            print(f"  [{lo_p:.2f},{hi_p:.2f})       {'---':>5}")
            continue
        avg_pred = subset["pred_value"].mean()
        actual   = subset["won"].mean()
        err      = avg_pred - actual  # positive = overconfident
        err_str  = f"+{err*100:.1f}%" if err >= 0 else f"{err*100:.1f}%"
        print(f"  [{lo_p:.2f},{hi_p:.2f})       {n:>5}  {avg_pred*100:>7.1f}%  {actual*100:>9.1f}%  {err_str:>9}")

    print()
    avg_pred_all = trades_df["pred_value"].mean()
    actual_all   = trades_df["won"].mean()
    err_all      = avg_pred_all - actual_all
    print(f"  {'OVERALL':<16}   {len(trades_df):>5}  {avg_pred_all*100:>7.1f}%  {actual_all*100:>9.1f}%  "
          f"  {err_all*100:+.1f}% (+ = overconfident)")

    print("\n[diagnostic] Interpretation:")
    print("  Net edge > 0 at bucket: model is EV-positive there (keep trades).")
    print("  Net edge < 0 at bucket: model loses money there (block those entries).")
    print("  Calibration error > 5%: model significantly overconfident (recalibrate Platt).")
    print("  Flat calibration curve: model has no discriminative power (rely on oracle lag).")


# ---------------------------------------------------------------------------
# Oracle lag backtest
# ---------------------------------------------------------------------------

def analyze_oracle_lag(trades_df: pd.DataFrame) -> None:
    """Analyze accuracy by |btc_delta| bucket if btc_delta column present."""
    if "btc_delta" not in trades_df.columns:
        print("\n[diagnostic] btc_delta column not found — skipping oracle lag analysis.")
        print("  Wire btc_delta into trade log to enable this analysis.")
        return

    DELTA_BUCKETS = [
        (0.00, 0.05, "|delta| < 0.05%"),
        (0.05, 0.10, "|delta| 0.05-0.10%"),
        (0.10, 0.20, "|delta| 0.10-0.20%"),
        (0.20, 0.40, "|delta| 0.20-0.40%"),
        (0.40, float("inf"), "|delta| > 0.40%"),
    ]

    trades_df = trades_df.copy()
    trades_df["abs_delta"] = trades_df["btc_delta"].abs() * 100  # to percent

    print("\n" + "=" * 72)
    print("ORACLE LAG ANALYSIS (accuracy by |btc_delta| at entry)")
    print("=" * 72)
    print(f"{'Delta bucket':<24} {'N':>5} {'HitRate':>8} {'Breakeven':>10} {'NetEdge':>9}")
    print("-" * 72)

    for lo, hi, label in DELTA_BUCKETS:
        mask = (trades_df["abs_delta"] >= lo) & (trades_df["abs_delta"] < hi)
        subset = trades_df[mask]
        n = len(subset)
        if n == 0:
            print(f"  {label:<22} {'---':>5}")
            continue
        hit_rate = subset["won"].mean()
        avg_be   = subset["breakeven"].mean()
        net_edge = hit_rate - avg_be
        edge_str = f"+{net_edge*100:.1f}%" if net_edge >= 0 else f"{net_edge*100:.1f}%"
        print(f"  {label:<22} {n:>5}  {hit_rate*100:>7.1f}%  {avg_be*100:>9.1f}%  {edge_str:>8}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("NN_POLY_BOT — DIAGNOSTIC ANALYSIS")
    print("=" * 72)
    print("Running backtest to collect trade data...")

    config = load_config()
    result = run_backtest(config)

    if result.trades.empty:
        print("[diagnostic] Backtest produced no trades.")
        sys.exit(1)

    trades = result.trades.copy()
    print(f"\nBacktest complete: {len(trades)} trades, "
          f"PF={result.summary.profit_factor:.3f}, "
          f"hit={result.summary.hit_rate*100:.1f}%")

    analyze_trades(trades)
    analyze_oracle_lag(trades)

    print("\n" + "=" * 72)
    print("NEXT STEPS based on diagnostic results:")
    print("  1. If net edge < 0 at all buckets: disable NN, rely on oracle lag only.")
    print("  2. If calibration error > 5%: refit Platt scaling (a >= 2.0 likely needed).")
    print("  3. If oracle lag shows >70% at |delta|>0.15%: enable Tier 2 in paper_trader.")
    print("=" * 72)


if __name__ == "__main__":
    main()
