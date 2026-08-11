"""
Model calibration diagnostic tool.

Reads live_decisions.csv + market_summaries.json to compute:
  - Prediction reliability (calibration curve by decile)
  - Hit rate by direction (LONG vs SHORT)
  - Short-bias diagnosis
  - Per-decile accuracy vs naive market baseline

Usage:
    python -m NN_Poly_bot.analysis.calibration_check [--log PATH] [--trader]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import load_config


def run_calibration_check(log_path: Path | None = None, use_trader_log: bool = False) -> None:
    cfg = load_config()
    live_cfg = cfg.raw.get("live", {})

    if log_path is None:
        if use_trader_log:
            log_path = Path(live_cfg.get(
                "live_trader_log_path",
                str(cfg.artifacts_root / "live_trader_decisions.csv"),
            ))
        else:
            log_path = Path(live_cfg.get(
                "decision_log_path",
                str(cfg.artifacts_root / "live_decisions.csv"),
            ))

    if not log_path.exists():
        print(f"Decision log not found: {log_path}")
        return

    df = pd.read_csv(log_path)
    if df.empty:
        print("Decision log is empty.")
        return

    # ── Load market outcomes ───────────────────────────────────────────────────
    summaries_path = cfg.data_root / "market_summaries.json"
    slug_to_winner: dict[str, float] = {}
    if summaries_path.exists():
        try:
            summaries = json.loads(summaries_path.read_text("utf-8"))
            for s in summaries:
                w = str(s.get("winner", "")).lower()
                if w in ("yes", "no"):
                    slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0
        except Exception as e:
            print(f"[WARN] Could not load market_summaries.json: {e}")

    n_trades = len(df)
    print(f"\n{'='*60}")
    print(f"  Calibration Check  ({log_path.name})")
    print(f"{'='*60}")
    print(f"  Total entries: {n_trades}")

    # ── Map outcomes ───────────────────────────────────────────────────────────
    if "slug" in df.columns and slug_to_winner:
        df["outcome_yes"] = df["slug"].map(slug_to_winner)
        matched = df["outcome_yes"].notna().sum()
        print(f"  Resolved outcomes matched: {matched}/{n_trades}")

        resolved = df[df["outcome_yes"].notna()].copy()
        if len(resolved) > 0:
            # For LONG (direction=1): win if YES resolves 1.0
            # For SHORT (direction=-1): win if YES resolves 0.0 (NO wins)
            resolved["won"] = (
                ((resolved["direction"] > 0) & (resolved["outcome_yes"] == 1.0)) |
                ((resolved["direction"] < 0) & (resolved["outcome_yes"] == 0.0))
            ).astype(float)

            long_df  = resolved[resolved["direction"] > 0]
            short_df = resolved[resolved["direction"] < 0]
            overall_hr = float(resolved["won"].mean())
            long_hr    = float(long_df["won"].mean()) if len(long_df) > 0 else float("nan")
            short_hr   = float(short_df["won"].mean()) if len(short_df) > 0 else float("nan")

            print(f"\n  Hit rates (resolved trades: {len(resolved)}):")
            print(f"    Overall : {overall_hr*100:.1f}%  (n={len(resolved)})")
            print(f"    LONG    : {long_hr*100:.1f}%  (n={len(long_df)})")
            print(f"    SHORT   : {short_hr*100:.1f}%  (n={len(short_df)})")

            # Break-even hit rates (Polymarket taker: 2% fee on winners)
            taker_offset = float(live_cfg.get("taker_offset", 0.02))
            avg_price_long  = float(long_df["yes_price"].mean())  if len(long_df)  > 0 else 0.5
            avg_price_short = float(short_df["yes_price"].mean()) if len(short_df) > 0 else 0.5
            # Long BE = (entry_price + fee) / 1.0; Short BE = (1-entry_price + fee) / 1.0
            be_long  = avg_price_long + taker_offset
            be_short = (1.0 - avg_price_short) + taker_offset
            print(f"\n  Break-even hit rates (avg price, taker_offset={taker_offset:.2f}):")
            print(f"    LONG  : {be_long*100:.1f}%  (actual: {long_hr*100:.1f}%  "
                  f"{'OK' if long_hr >= be_long else 'LOSING'})")
            print(f"    SHORT : {be_short*100:.1f}%  (actual: {short_hr*100:.1f}%  "
                  f"{'OK' if short_hr >= be_short else 'LOSING'})")

            # ── Calibration by decile ──────────────────────────────────────────
            print(f"\n  Calibration by pred_value decile:")
            print(f"    {'Decile':12s}  {'Pred_mean':10s}  {'Hit_rate':10s}  {'N':>5s}")
            resolved["pred_decile"] = pd.qcut(resolved["pred_value"], q=10,
                                               labels=False, duplicates="drop")
            by_decile = resolved.groupby("pred_decile").agg(
                pred_mean=("pred_value", "mean"),
                hit_rate=("won", "mean"),
                n=("won", "count"),
            )
            for _, row in by_decile.iterrows():
                flag = " <-- underconf" if row["hit_rate"] > row["pred_mean"] + 0.05 else (
                       " <-- overconf"  if row["hit_rate"] < row["pred_mean"] - 0.05 else "")
                print(f"    [{row['pred_mean']:.2f}]      "
                      f"{row['pred_mean']:.4f}      {row['hit_rate']:.4f}      "
                      f"{int(row['n']):>5d}{flag}")
    else:
        print("  [INFO] No slug-outcome data available — skipping hit rate analysis.")
        print("         Ensure market_summaries.json is up to date.")

    # ── Short-bias diagnosis ───────────────────────────────────────────────────
    long_n  = int((df["direction"] > 0).sum())
    short_n = int((df["direction"] < 0).sum())
    long_pct  = long_n  / n_trades * 100
    short_pct = short_n / n_trades * 100
    print(f"\n  Direction split: LONG={long_n} ({long_pct:.1f}%)  "
          f"SHORT={short_n} ({short_pct:.1f}%)")
    if short_pct > 65:
        print(f"  [!] SHORT BIAS DETECTED ({short_pct:.1f}% SHORT). "
              "Model is predicting NO too often. "
              "Consider checking if YES resolution rate has increased recently.")
    elif long_pct > 65:
        print(f"  [!] LONG BIAS DETECTED ({long_pct:.1f}% LONG). ")

    # ── Pred vs market alignment ───────────────────────────────────────────────
    df["pred_minus_market"] = df["pred_value"] - df["yes_price"]
    avg_bias = float(df["pred_minus_market"].mean())
    std_bias = float(df["pred_minus_market"].std())
    print(f"\n  Pred - market bias: mean={avg_bias:+.4f}  std={std_bias:.4f}")
    if avg_bias < -0.03:
        print(f"  [!] Model systematically UNDERPREDICTS vs market by {abs(avg_bias):.4f}. "
              "This suggests short bias or stale calibration.")
    elif avg_bias > 0.03:
        print(f"  [!] Model systematically OVERPREDICTS vs market by {avg_bias:.4f}. "
              "This could cause too many LONG entries.")

    # ── Entropy distribution ───────────────────────────────────────────────────
    print(f"\n  Entropy distribution of executed trades:")
    bins = [0.0, 0.3, 0.5, 0.6, 0.65, 0.70, 0.80, 1.0]
    for lo, hi in zip(bins[:-1], bins[1:]):
        cnt = int(((df["entropy"] >= lo) & (df["entropy"] < hi)).sum())
        bar = "#" * min(cnt, 40)
        print(f"    H[{lo:.2f}-{hi:.2f}): {bar} {cnt}")

    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Model calibration check")
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--trader", action="store_true",
                        help="Use live_trader_decisions.csv")
    args = parser.parse_args()
    run_calibration_check(log_path=args.log, use_trader_log=args.trader)


if __name__ == "__main__":
    main()
