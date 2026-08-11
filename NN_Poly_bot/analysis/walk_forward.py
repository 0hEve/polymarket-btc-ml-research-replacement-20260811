from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from NN_Poly_bot.backtesting.backtester import run_backtest
from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.data.loader import get_complete_market_slugs


@dataclass
class FoldStats:
    fold: int
    n_markets: int
    n_trades: int
    total_return: float
    sharpe: float
    profit_factor: float
    max_drawdown: float


def _split_chronological(slugs: list[str], n_folds: int) -> list[list[str]]:
    if n_folds <= 1:
        return [slugs]
    n = len(slugs)
    fold_sizes = [n // n_folds] * n_folds
    for i in range(n % n_folds):
        fold_sizes[i] += 1
    out: list[list[str]] = []
    start = 0
    for size in fold_sizes:
        out.append(slugs[start : start + size])
        start += size
    return out


def run_walk_forward(n_folds: int = 5) -> pd.DataFrame:
    cfg = load_config()
    all_slugs = get_complete_market_slugs(cfg)
    folds = _split_chronological(all_slugs, n_folds=n_folds)

    rows: list[FoldStats] = []
    print(f"Walk-forward evaluation: {len(all_slugs)} markets across {len(folds)} folds")
    for i, fold_slugs in enumerate(folds, start=1):
        if not fold_slugs:
            continue
        result = run_backtest(cfg, allowed_slugs=fold_slugs, quiet=True)
        s = result.summary
        rows.append(
            FoldStats(
                fold=i,
                n_markets=len(fold_slugs),
                n_trades=int(s.n_trades),
                total_return=float(s.total_return),
                sharpe=float(s.sharpe),
                profit_factor=float(s.profit_factor),
                max_drawdown=float(s.max_drawdown),
            )
        )
        print(
            f"  Fold {i}: markets={len(fold_slugs)} trades={s.n_trades} "
            f"ret={s.total_return*100:.2f}% PF={s.profit_factor:.2f} "
            f"Sharpe={s.sharpe:.3f} DD={s.max_drawdown*100:.2f}%"
        )

    df = pd.DataFrame([r.__dict__ for r in rows])
    if df.empty:
        return df

    print("\nWalk-forward summary")
    print(
        f"  median PF={df['profit_factor'].median():.2f} | "
        f"p25 PF={df['profit_factor'].quantile(0.25):.2f} | "
        f"median Sharpe={df['sharpe'].median():.3f} | "
        f"worst DD={df['max_drawdown'].min()*100:.2f}%"
    )

    pass_pf = df["profit_factor"].median() >= 1.7 and df["profit_factor"].quantile(0.25) >= 1.3
    pass_sh = df["sharpe"].median() >= 1.2
    print(f"  Promotion gate: PF={'PASS' if pass_pf else 'FAIL'} Sharpe={'PASS' if pass_sh else 'FAIL'}")
    return df


if __name__ == "__main__":
    run_walk_forward(n_folds=5)
