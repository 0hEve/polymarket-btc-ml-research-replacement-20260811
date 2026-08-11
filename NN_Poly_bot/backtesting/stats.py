from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceStats:
    final_bankroll: float
    total_return: float
    n_trades: int
    hit_rate: float
    max_drawdown: float
    sharpe: float
    profit_factor: float = 0.0
    n_markets: int = 0
    trades_per_market: float = 0.0
    avg_market_investment_fraction: float = 0.0


def compute_drawdown_curve(equity: pd.Series) -> pd.Series:
    peaks = equity.cummax()
    drawdown = (equity - peaks) / peaks.replace(0, np.nan)
    return drawdown.fillna(0.0)


def compute_sharpe(returns: pd.Series, risk_free: float = 0.0) -> float:
    if returns.empty:
        return 0.0
    excess = returns - risk_free
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std)


def summarize_performance(
    equity: pd.Series,
    trades: pd.DataFrame,
    n_markets: int | None = None,
) -> PerformanceStats:
    final_bankroll = float(equity.iloc[-1]) if not equity.empty else 1.0
    initial = float(equity.iloc[0]) if not equity.empty else 1.0
    total_return = (final_bankroll - initial) / initial if initial else 0.0
    n_trades = int(len(trades))
    hit_rate = float((trades["pnl"] > 0).mean()) if "pnl" in trades.columns and n_trades else 0.0

    drawdown = compute_drawdown_curve(equity)
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0

    # Profit factor: gross wins / |gross losses|
    if "pnl" in trades.columns and n_trades > 0:
        gross_win = float(trades.loc[trades["pnl"] > 0, "pnl"].sum())
        gross_loss = float(trades.loc[trades["pnl"] < 0, "pnl"].sum())
        profit_factor = abs(gross_win / gross_loss) if gross_loss != 0 else float("inf")
    else:
        profit_factor = 0.0

    # Sharpe computed on equity-curve step returns (portfolio volatility per market step).
    # Keep zero-return periods so values remain comparable across trade-frequency regimes.
    step_rets = equity.pct_change().dropna()
    if len(step_rets) > 1:
        sharpe = compute_sharpe(step_rets)
    else:
        sharpe = 0.0

    if n_markets is None:
        n_markets = max(0, len(equity) - 1) if not equity.empty else 0
    trades_per_market = float(n_trades / n_markets) if n_markets else 0.0
    avg_market_investment_fraction = 0.0
    if (
        n_trades > 0
        and "invested" in trades.columns
        and "bankroll_at_start" in trades.columns
    ):
        denom = trades["bankroll_at_start"].replace(0, np.nan)
        market_fracs = (trades["invested"] / denom).replace([np.inf, -np.inf], np.nan).dropna()
        if not market_fracs.empty:
            avg_market_investment_fraction = float(market_fracs.mean())

    return PerformanceStats(
        final_bankroll=final_bankroll,
        total_return=total_return,
        n_trades=n_trades,
        hit_rate=hit_rate,
        max_drawdown=max_drawdown,
        sharpe=sharpe,
        profit_factor=profit_factor,
        n_markets=int(n_markets),
        trades_per_market=trades_per_market,
        avg_market_investment_fraction=avg_market_investment_fraction,
    )
