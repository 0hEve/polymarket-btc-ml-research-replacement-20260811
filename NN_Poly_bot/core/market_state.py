from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MarketSnapshot:
    slug: str
    step_idx: int
    yes_price: float
    pred_yes: float
    time_elapsed_frac: float
    end_ts: float | None = None
    no_price: float | None = None


@dataclass
class PositionState:
    yes_shares: float = 0.0
    no_shares: float = 0.0
    invested_yes: float = 0.0
    invested_no: float = 0.0
    fees: float = 0.0
    trade_count: int = 0
    entry_price: float | None = None
    entry_pred: float | None = None
    entry_divergence: float | None = None
    entry_time_frac: float | None = None
