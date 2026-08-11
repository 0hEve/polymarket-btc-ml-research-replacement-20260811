"""
Backtest Analysis Tool
======================
Runs after a backtest to extract actionable insights:
- Win rate by price zone (helps tune long_yes_max, short_no_max)
- Win rate by divergence bucket (helps tune edge_threshold)
- Equity curve stats and drawdown analysis
- Optimal edge_threshold recommendation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(trades_df: pd.DataFrame, equity: pd.Series, config_raw: dict) -> dict:
    """Run full analysis on backtest output. Returns dict of insights."""
    results = {}

    if trades_df.empty:
        print("[analysis] No trades to analyze.")
        return results

    n = len(trades_df)
    hit_rate = float((trades_df["pnl"] > 0).mean())
    avg_win  = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].mean()) if hit_rate > 0 else 0.0
    avg_loss = float(trades_df.loc[trades_df["pnl"] < 0, "pnl"].mean()) if hit_rate < 1 else 0.0
    gross_win  = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()) if hit_rate > 0 else 0.0
    gross_loss = float(trades_df.loc[trades_df["pnl"] < 0, "pnl"].sum()) if hit_rate < 1 else 0.0
    profit_factor = abs(gross_win / gross_loss) if gross_loss != 0 else float("inf")

    print(f"\n{'='*60}")
    print(f" BACKTEST ANALYSIS ({n} trades)")
    print(f"{'='*60}")
    print(f"  Hit Rate:       {hit_rate*100:.1f}%")
    print(f"  Avg Win:        ${avg_win:.3f}")
    print(f"  Avg Loss:       ${avg_loss:.3f}")
    n_markets = max(1, len(equity) - 1) if equity is not None else 1
    trades_per_market = n / n_markets
    print(f"  Profit Factor:  {profit_factor:.2f}  (>1.5 = good, >2.0 = great)")
    print(f"  Trades/market: {trades_per_market:.3f}  (markets={n_markets})")
    results.update({
        "hit_rate": hit_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "trades_per_market": trades_per_market,
        "n_markets": n_markets,
    })

    # ------------------------------------------------------------------ #
    # LONG vs SHORT breakdown                                              #
    # ------------------------------------------------------------------ #
    if "direction" in trades_df.columns:
        longs  = trades_df[trades_df["direction"] > 0]
        shorts = trades_df[trades_df["direction"] < 0]
        print(f"\n  LONG  trades: {len(longs):4d}  hit={100*(longs['pnl']>0).mean():.1f}%  pnl=${longs['pnl'].sum():.2f}")
        print(f"  SHORT trades: {len(shorts):4d}  hit={100*(shorts['pnl']>0).mean():.1f}%  pnl=${shorts['pnl'].sum():.2f}")

    # ------------------------------------------------------------------ #
    # WIN RATE BY YES PRICE ZONE (from direction × resolution)            #
    # ------------------------------------------------------------------ #
    if "invested" in trades_df.columns and "yes_shares" in trades_df.columns:
        # Approximate entry YES price from total invested / yes shares
        yes_mask = trades_df["yes_shares"] > 0
        long_trades = trades_df[yes_mask].copy()
        if not long_trades.empty:
            long_trades["yes_price"] = long_trades["invested"] / long_trades["yes_shares"].replace(0, np.nan)
            long_trades = long_trades.dropna(subset=["yes_price"])
            if not long_trades.empty:
                bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                labels = [f"{a:.1f}-{b:.1f}" for a, b in zip(bins[:-1], bins[1:])]
                long_trades["zone"] = pd.cut(long_trades["yes_price"], bins=bins, labels=labels)
                zone_stats = long_trades.groupby("zone", observed=True).agg(
                    n=("pnl", "count"),
                    hit=("pnl", lambda x: (x > 0).mean()),
                    pnl=("pnl", "sum"),
                ).dropna()
                print(f"\n  LONG win rate by YES price zone:")
                for zone, row in zone_stats.iterrows():
                    bar = "#" * int(row["hit"] * 20)
                    print(f"    {zone}: n={int(row['n']):3d}  hit={row['hit']*100:.1f}%  [{bar:<20}]  pnl=${row['pnl']:.2f}")

    # ------------------------------------------------------------------ #
    # WIN RATE BY DIVERGENCE BUCKET — split by direction                  #
    # ------------------------------------------------------------------ #
    if "entry_divergence" in trades_df.columns and "direction" in trades_df.columns:
        div_df = trades_df.dropna(subset=["entry_divergence"]).copy()
        if not div_df.empty:
            div_df["abs_div"] = div_df["entry_divergence"].abs()
            bins = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.0]
            labels = [f"{a:.2f}-{b:.2f}" for a, b in zip(bins[:-1], bins[1:])]
            div_df["div_bucket"] = pd.cut(div_df["abs_div"], bins=bins, labels=labels)
            div_stats = div_df.groupby("div_bucket", observed=True).agg(
                n=("pnl", "count"),
                hit=("pnl", lambda x: (x > 0).mean()),
                pnl=("pnl", "sum"),
            ).dropna()
            print(f"\n  WIN RATE BY DIVERGENCE (|price-pred|) — ALL trades:")
            for bucket, row in div_stats.iterrows():
                bar = "#" * int(row["hit"] * 20)
                flag = " <-- sweet spot" if row["hit"] > 0.6 and row["n"] >= 5 else ""
                print(f"    {bucket}: n={int(row['n']):3d}  hit={row['hit']*100:.1f}%  [{bar:<20}]  pnl=${row['pnl']:.2f}{flag}")
            # Per-direction breakdown
            for label, direction_mask in [("LONG", div_df["direction"] > 0), ("SHORT", div_df["direction"] < 0)]:
                sub = div_df[direction_mask]
                if sub.empty:
                    continue
                sub_stats = sub.groupby("div_bucket", observed=True).agg(
                    n=("pnl", "count"), hit=("pnl", lambda x: (x > 0).mean()), pnl=("pnl", "sum"),
                ).dropna()
                if sub_stats.empty:
                    continue
                print(f"\n  WIN RATE BY DIVERGENCE — {label} only:")
                for bucket, row in sub_stats.iterrows():
                    bar = "#" * int(row["hit"] * 20)
                    print(f"    {bucket}: n={int(row['n']):3d}  hit={row['hit']*100:.1f}%  [{bar:<20}]  pnl=${row['pnl']:.2f}")

    # ------------------------------------------------------------------ #
    # WIN RATE BY TIME IN MARKET (tune timing)                            #
    # ------------------------------------------------------------------ #
    if "entry_time_frac" in trades_df.columns:
        time_df = trades_df.dropna(subset=["entry_time_frac"]).copy()
        if not time_df.empty:
            bins = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 1.0]
            labels = [f"{a:.0%}-{b:.0%}" for a, b in zip(bins[:-1], bins[1:])]
            time_df["time_bucket"] = pd.cut(time_df["entry_time_frac"], bins=bins, labels=labels)
            time_stats = time_df.groupby("time_bucket", observed=True).agg(
                n=("pnl", "count"),
                hit=("pnl", lambda x: (x > 0).mean()),
                pnl=("pnl", "sum"),
            ).dropna()
            print(f"\n  WIN RATE BY ENTRY TIME (time_elapsed_frac):")
            for tbucket, row in time_stats.iterrows():
                bar = "#" * int(row["hit"] * 20)
                print(f"    {tbucket}: n={int(row['n']):3d}  hit={row['hit']*100:.1f}%  [{bar:<20}]  pnl=${row['pnl']:.2f}")

    # ------------------------------------------------------------------ #
    # SHORT WIN RATE BY NO PRICE ZONE                                      #
    # ------------------------------------------------------------------ #
    if "direction" in trades_df.columns and "entry_price" in trades_df.columns:
        short_trades = trades_df[(trades_df["direction"] < 0)].dropna(subset=["entry_price"]).copy()
        if not short_trades.empty:
            short_trades["no_price"] = 1.0 - short_trades["entry_price"]
            bins = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
            labels = [f"{a:.1f}-{b:.1f}" for a, b in zip(bins[:-1], bins[1:])]
            short_trades["zone"] = pd.cut(short_trades["no_price"], bins=bins, labels=labels)
            zone_s = short_trades.groupby("zone", observed=True).agg(
                n=("pnl", "count"),
                hit=("pnl", lambda x: (x > 0).mean()),
                pnl=("pnl", "sum"),
            ).dropna()
            print(f"\n  SHORT win rate by NO price zone:")
            for zone, row in zone_s.iterrows():
                bar = "#" * int(row["hit"] * 20)
                print(f"    {zone}: n={int(row['n']):3d}  hit={row['hit']*100:.1f}%  [{bar:<20}]  pnl=${row['pnl']:.2f}")

    # ------------------------------------------------------------------ #
    # EQUITY CURVE STATS                                                   #
    # ------------------------------------------------------------------ #
    if not equity.empty:
        start = float(equity.iloc[0])
        end   = float(equity.iloc[-1])
        ret   = (end - start) / start * 100
        peaks = equity.cummax()
        dd    = ((equity - peaks) / peaks).min() * 100
        import numpy as _np
        from NN_Poly_bot.backtesting.stats import compute_sharpe
        step_rets = equity.pct_change().dropna()
        sharpe = compute_sharpe(step_rets) if len(step_rets) > 1 else 0.0
        print(f"\n  EQUITY CURVE:")
        print(f"    Start: ${start:.2f}  End: ${end:.2f}  Return: {ret:+.2f}%")
        print(f"    Max Drawdown: {dd:.2f}%  Sharpe: {sharpe:.3f}")
        results.update({"total_return": ret, "max_drawdown": dd, "sharpe": sharpe})

    # ------------------------------------------------------------------ #
    # EDGE THRESHOLD RECOMMENDATION                                        #
    # ------------------------------------------------------------------ #
    # If we tracked divergences, find the threshold that maximizes expected value
    print(f"\n  PARAMETER RECOMMENDATIONS:")
    if hit_rate > 0.6:
        print(f"    [OK] Hit rate {hit_rate*100:.1f}% is healthy (>60%)")
    elif hit_rate > 0.5:
        print(f"    [~]  Hit rate {hit_rate*100:.1f}% marginal -- consider raising edge_threshold")
    else:
        print(f"    [X]  Hit rate {hit_rate*100:.1f}% too low -- raise edge_threshold or retrain")

    if profit_factor > 2.0:
        print(f"    [OK] Profit factor {profit_factor:.2f} excellent -- consider slightly lower edge_threshold for more volume")
    elif profit_factor > 1.3:
        print(f"    [OK] Profit factor {profit_factor:.2f} healthy")
    else:
        print(f"    [~]  Profit factor {profit_factor:.2f} low -- need better calibration or higher edge_threshold")

    obj_gates = config_raw.get("backtest", {}).get("objective_gates", {}) if config_raw else {}
    min_tpm = float(obj_gates.get("min_trades_per_market", 0.0))
    min_avg_inv = float(obj_gates.get("min_avg_market_investment_fraction", 0.0))
    max_avg_inv = float(obj_gates.get("max_avg_market_investment_fraction", 1.0))
    if trades_per_market < min_tpm:
        print(f"    [~]  Trades per market {trades_per_market:.3f} below target {min_tpm:.3f} -- raise max_trades_per_market, widen symmetric zone, or lower edge thresholds within tuning_bounds.")
    else:
        print(f"    [OK] Trades per market {trades_per_market:.3f} meets target {min_tpm:.3f}")

    # Kelly fraction check
    if not trades_df.empty and "invested" in trades_df.columns:
        bankroll_col = "bankroll" if "bankroll" in trades_df.columns else None
        if "bankroll_at_start" in trades_df.columns:
            market_inv_frac = (trades_df["invested"] / trades_df["bankroll_at_start"].replace(0, np.nan)).dropna()
            if not market_inv_frac.empty:
                avg_market_inv = float(market_inv_frac.mean())
                print(f"    Avg investment per traded market: {avg_market_inv*100:.2f}% of bankroll_at_start")
                if avg_market_inv < min_avg_inv:
                    print(f"    [~]  Deployment {avg_market_inv:.3f} below target floor {min_avg_inv:.3f} -- increase per_trade/min_trade position fraction.")
                elif avg_market_inv > max_avg_inv:
                    print(f"    [~]  Deployment {avg_market_inv:.3f} above target ceiling {max_avg_inv:.3f} -- reduce kelly/per-trade caps.")
                else:
                    print(f"    [OK] Deployment {avg_market_inv:.3f} within target band [{min_avg_inv:.3f}, {max_avg_inv:.3f}]")
        if bankroll_col:
            avg_invest_frac = (trades_df["invested"] / trades_df[bankroll_col]).mean()
            print(f"    Avg investment per trade: {avg_invest_frac*100:.2f}% of bankroll")
            if avg_invest_frac < 0.01:
                print(f"    [~]  Very small bets -- consider raising kelly_fraction")
            elif avg_invest_frac > 0.15:
                print(f"    [~]  Large bets -- consider lower kelly_fraction for safety")

    print(f"{'='*60}\n")
    return results


def run_analysis_from_csv(trades_csv: Path, equity_csv: Path | None = None) -> None:
    """Entry point when run standalone with saved trade data."""
    trades = pd.read_csv(trades_csv)
    equity = pd.read_csv(equity_csv).squeeze() if equity_csv and Path(equity_csv).exists() else pd.Series()
    analyze(trades, equity, {})


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_analysis_from_csv(Path(sys.argv[1]))
    else:
        # Run backtest and analyze
        from NN_Poly_bot.config.env import load_config
        from NN_Poly_bot.backtesting.backtester import run_backtest
        cfg = load_config()
        result = run_backtest(cfg)
        analyze(result.trades, result.equity_curve, cfg.raw)
