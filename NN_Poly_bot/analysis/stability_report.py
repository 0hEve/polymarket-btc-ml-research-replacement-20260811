"""
Stability report: run N consecutive independent backtest windows and measure
variance of key metrics. This reveals whether performance is skill or luck.

Usage:
    python -m NN_Poly_bot.analysis.stability_report [--windows 5] [--size 250]
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

from NN_Poly_bot.backtesting.backtester import run_backtest
from NN_Poly_bot.config.env import Config, load_config


def _coeff_of_variation(values: list[float]) -> float:
    arr = np.array(values, dtype=float)
    mean = arr.mean()
    return float(arr.std() / abs(mean)) if mean != 0 else float("inf")


def run_stability_report(
    n_windows: int = 5,
    window_size: int = 250,
    quiet: bool = False,
) -> dict:
    """Run n_windows consecutive backtest windows and report metric variance.

    Each window is the NEXT consecutive slice of markets (rotate=True), so
    windows are non-overlapping and sequential — giving a genuine out-of-sample
    multi-window estimate of edge stability.
    """
    base_cfg = load_config()

    rows: list[dict] = []
    for i in range(n_windows):
        cfg = Config(raw=deepcopy(base_cfg.raw))
        cfg.raw["backtest"]["backtest_window_size"] = window_size
        cfg.raw["backtest"]["rotate_backtest_windows"] = True

        res = run_backtest(cfg, quiet=True)
        s = res.summary
        row = {
            "window": i + 1,
            "n_markets": int(s.n_markets),
            "n_trades": int(s.n_trades),
            "trades_per_market": round(float(s.trades_per_market), 4),
            "profit_factor": round(float(s.profit_factor), 3),
            "sharpe": round(float(s.sharpe), 4),
            "total_return_pct": round(float(s.total_return) * 100, 2),
            "max_drawdown_pct": round(float(s.max_drawdown) * 100, 2),
            "hit_rate_pct": round(float(s.hit_rate) * 100, 1),
        }
        rows.append(row)
        if not quiet:
            print(
                f"  Window {i+1}/{n_windows}: "
                f"markets={row['n_markets']}  trades={row['n_trades']}  "
                f"TPM={row['trades_per_market']:.3f}  "
                f"PF={row['profit_factor']:.2f}  "
                f"Sh={row['sharpe']:.3f}  "
                f"ret={row['total_return_pct']:+.1f}%  "
                f"DD={row['max_drawdown_pct']:.1f}%  "
                f"hit={row['hit_rate_pct']:.0f}%"
            )

    def _stats(key: str) -> dict:
        vals = [r[key] for r in rows]
        return {
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "p25": round(float(np.percentile(vals, 25)), 4),
            "cov": round(_coeff_of_variation(vals), 3),
        }

    summary = {
        "n_windows": n_windows,
        "window_size": window_size,
        "profit_factor": _stats("profit_factor"),
        "sharpe": _stats("sharpe"),
        "total_return_pct": _stats("total_return_pct"),
        "max_drawdown_pct": _stats("max_drawdown_pct"),
        "hit_rate_pct": _stats("hit_rate_pct"),
        "trades_per_market": _stats("trades_per_market"),
        "windows": rows,
    }

    return summary


def _print_report(summary: dict) -> None:
    n = summary["n_windows"]
    sz = summary["window_size"]
    print(f"\n{'='*70}")
    print(f" STABILITY REPORT  ({n} windows × {sz} markets = {n*sz} total markets)")
    print(f"{'='*70}")

    hdr = f"  {'Metric':<22} {'Mean':>8} {'Median':>8} {'Std':>8} {'p25':>8} {'Min':>8} {'Max':>8} {'CoV':>7}"
    print(hdr)
    print("  " + "-" * 68)

    metrics = [
        ("Profit Factor", "profit_factor"),
        ("Sharpe Ratio", "sharpe"),
        ("Total Return %", "total_return_pct"),
        ("Max Drawdown %", "max_drawdown_pct"),
        ("Hit Rate %", "hit_rate_pct"),
        ("Trades / Market", "trades_per_market"),
    ]
    for label, key in metrics:
        s = summary[key]
        print(
            f"  {label:<22} {s['mean']:>8.3f} {s['median']:>8.3f} "
            f"{s['std']:>8.3f} {s['p25']:>8.3f} "
            f"{s['min']:>8.3f} {s['max']:>8.3f} {s['cov']:>7.2f}"
        )

    print(f"\n  Profit Factor CoV: {summary['profit_factor']['cov']:.2f} "
          f"(lower = more stable; <0.3 = good, <0.5 = acceptable)")
    pf_vals = [r["profit_factor"] for r in summary["windows"]]
    n_above_1 = sum(1 for v in pf_vals if v >= 1.0)
    n_above_15 = sum(1 for v in pf_vals if v >= 1.5)
    n_above_2 = sum(1 for v in pf_vals if v >= 2.0)
    print(f"  PF >= 1.0 (profitable): {n_above_1}/{n}  |  "
          f"PF >= 1.5: {n_above_15}/{n}  |  "
          f"PF >= 2.0: {n_above_2}/{n}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Backtest stability report")
    parser.add_argument("--windows", type=int, default=5, help="Number of windows")
    parser.add_argument("--size", type=int, default=250, help="Markets per window")
    args = parser.parse_args()

    print(f"\nRunning stability report: {args.windows} windows × {args.size} markets...")
    summary = run_stability_report(n_windows=args.windows, window_size=args.size)
    _print_report(summary)

    out_path = load_config().artifacts_root / "stability_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
