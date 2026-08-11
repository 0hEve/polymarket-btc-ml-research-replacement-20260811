"""
Live trading decision log summary.

Usage:
    python -m NN_Poly_bot.analysis.live_summary [--log PATH] [--trader]

Flags:
    --log PATH      Path to decision CSV (default: live_decisions.csv)
    --trader        Use live_trader_decisions.csv instead of live_decisions.csv
"""
from __future__ import annotations

import argparse
import math
from collections import deque
from pathlib import Path

import pandas as pd

from NN_Poly_bot.config.env import load_config


def _entropy(p: float) -> float:
    _p = max(1e-9, min(1.0 - 1e-9, p))
    return -(_p * math.log(_p) + (1.0 - _p) * math.log(1.0 - _p))


def summarize_live_performance(log_path: Path | None = None, use_trader_log: bool = False) -> None:
    """
    Summarize live paper-trading or live-trading decisions.

    Reads live_decisions.csv (or live_trader_decisions.csv with --trader).
    Columns: timestamp, slug, token_id, direction, yes_price, pred_value,
             divergence, entropy, shares, cost, fee, bankroll_before,
             bankroll_after, regime_yes_rate, dd_kelly
    """
    cfg = load_config()
    if log_path is None:
        live_cfg = cfg.raw["live"]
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
        print(f"No decision log found at {log_path}")
        return

    df = pd.read_csv(log_path)
    if df.empty:
        print("Decision log is empty.")
        return

    n_trades = len(df)

    # ── Direction split ────────────────────────────────────────────────────────
    long_n  = int((df["direction"] > 0).sum())
    short_n = int((df["direction"] < 0).sum())
    long_pct  = long_n  / n_trades * 100
    short_pct = short_n / n_trades * 100

    # ── Bankroll ───────────────────────────────────────────────────────────────
    bankroll_start = float(df["bankroll_before"].iloc[0])
    bankroll_end   = float(df["bankroll_after"].iloc[-1])
    bankroll_delta = bankroll_end - bankroll_start
    bankroll_ret   = bankroll_delta / bankroll_start if bankroll_start != 0 else 0.0
    bankroll_peak  = float(df["bankroll_after"].max())
    max_dd         = (bankroll_peak - bankroll_end) / bankroll_peak if bankroll_peak > 0 else 0.0

    # ── Prediction quality ─────────────────────────────────────────────────────
    avg_pred      = float(df["pred_value"].mean())
    avg_divergence = float(df["divergence"].mean())
    avg_entropy   = float(df["entropy"].mean())
    pct_high_conf = float((df["entropy"] < 0.65).mean()) * 100

    print(f"\n{'='*60}")
    print(f"  Live Decisions Summary  ({log_path.name})")
    print(f"{'='*60}")
    print(f"  Trades        : {n_trades}")
    print(f"  LONG          : {long_n} ({long_pct:.1f}%)")
    print(f"  SHORT         : {short_n} ({short_pct:.1f}%)")
    if long_pct > 70 or short_pct > 70:
        dominant = "LONG" if long_pct > 70 else "SHORT"
        print(f"  [!] Direction bias: {dominant} {max(long_pct, short_pct):.1f}% — "
              f"possible systematic model bias")

    print(f"\n  Bankroll start: ${bankroll_start:.2f}")
    print(f"  Bankroll end  : ${bankroll_end:.2f}")
    print(f"  Net P&L       : ${bankroll_delta:+.2f} ({bankroll_ret*100:+.2f}%)")
    print(f"  Peak balance  : ${bankroll_peak:.2f}")
    print(f"  Max DD (end)  : {max_dd*100:.1f}%")

    print(f"\n  Avg pred_value: {avg_pred:.4f}")
    print(f"  Avg divergence: {avg_divergence:.4f}")
    print(f"  Avg entropy   : {avg_entropy:.4f}")
    print(f"  High-conf (H<0.65): {pct_high_conf:.1f}%")

    # ── Prediction histogram ───────────────────────────────────────────────────
    print(f"\n  Prediction distribution (pred_value):")
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for lo, hi in zip(bins[:-1], bins[1:]):
        cnt = int(((df["pred_value"] >= lo) & (df["pred_value"] < hi)).sum())
        bar = "#" * min(cnt, 50)
        print(f"    [{lo:.1f}-{hi:.1f}): {bar} {cnt}")

    # ── Rolling 20-trade hit rate from bankroll deltas ─────────────────────────
    # Proxy: each entry's (bankroll_after - bankroll_before) < 0 (cost outflow)
    # So per-market win/loss is not in individual entry rows; skip for now.

    # ── Direction bias diagnosis ───────────────────────────────────────────────
    print(f"\n  Pred vs market direction alignment:")
    df["pred_direction"] = (df["pred_value"] > 0.5).astype(int) * 2 - 1  # +1/-1
    df["trade_direction"] = df["direction"].apply(lambda x: 1 if x > 0 else -1)
    aligned = (df["pred_direction"] == df["trade_direction"]).mean()
    print(f"    Pred-trade alignment: {aligned*100:.1f}%")

    # Model vs market: does pred_value tend to be above or below yes_price?
    df["pred_minus_market"] = df["pred_value"] - df["yes_price"]
    avg_bias = float(df["pred_minus_market"].mean())
    if abs(avg_bias) > 0.02:
        bias_dir = "ABOVE" if avg_bias > 0 else "BELOW"
        print(f"    [!] Systematic pred bias: model predicts {bias_dir} market by "
              f"{abs(avg_bias):.4f} on average — possible calibration drift")
    else:
        print(f"    Pred-market mean bias: {avg_bias:+.4f} (OK)")

    # ── UTC hour breakdown (if timestamp is unix) ──────────────────────────────
    try:
        df["hour_utc"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.hour
        print(f"\n  Trades by UTC hour:")
        hour_counts = df.groupby("hour_utc")["direction"].count()
        for h, cnt in hour_counts.items():
            bar = "#" * min(cnt, 40)
            print(f"    {h:02d}:00  {bar} {cnt}")
    except Exception:
        pass

    # ── Per-slug summary ───────────────────────────────────────────────────────
    if "slug" in df.columns and df["slug"].notna().any():
        by_slug = (
            df.groupby("slug").agg(
                trades=("direction", "count"),
                avg_pred=("pred_value", "mean"),
                avg_div=("divergence", "mean"),
                long_pct=("direction", lambda x: (x > 0).mean() * 100),
                total_cost=("cost", "sum"),
            )
            .sort_values("trades", ascending=False)
        )
        print(f"\n  Per-slug breakdown (top 10):")
        print(by_slug.head(10).round(3).to_string())

    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live trading decision log summary")
    parser.add_argument("--log", type=Path, default=None, help="Path to decision CSV")
    parser.add_argument("--trader", action="store_true",
                        help="Use live_trader_decisions.csv")
    args = parser.parse_args()
    summarize_live_performance(log_path=args.log, use_trader_log=args.trader)


if __name__ == "__main__":
    main()
