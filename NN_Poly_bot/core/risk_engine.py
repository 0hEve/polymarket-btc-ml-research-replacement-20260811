from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RiskParams:
    kelly_fraction: float
    use_drawdown_guard: bool
    dd_reduce_threshold: float
    dd_hard_threshold: float
    adaptive_kelly: bool
    per_trade_position_fraction: float
    min_trade_position_fraction: float
    min_bet_dollars: float
    min_shares: float
    share_rounding: float
    is_maker: bool


def compute_dd_kelly(
    *,
    kelly_fraction: float,
    use_drawdown_guard: bool,
    peak_bankroll: float,
    bankroll: float,
    dd_reduce_threshold: float,
    dd_hard_threshold: float,
) -> float:
    if not use_drawdown_guard or peak_bankroll <= 0:
        return kelly_fraction
    current_dd = max(0.0, (peak_bankroll - bankroll) / peak_bankroll)
    if current_dd >= dd_hard_threshold:
        return kelly_fraction * 0.50
    if current_dd >= dd_reduce_threshold:
        return kelly_fraction * 0.50
    return kelly_fraction


def scale_kelly_by_conviction(
    base_kelly: float,
    pred_value: float,
    min_scale: float = 0.5,
    max_scale: float = 1.2,
) -> float:
    """Scale Kelly fraction by prediction distance from 0.5.

    Predictions near 0.5 (low conviction) get reduced sizing;
    predictions far from 0.5 (high conviction) get boosted sizing.
    Linear ramp: min_scale at conviction=0.05, max_scale at conviction=0.25+.
    """
    conviction = abs(pred_value - 0.5)  # 0.0 to 0.5
    scale = min_scale + (conviction - 0.05) / 0.20 * (max_scale - min_scale)
    return base_kelly * max(min_scale, min(max_scale, scale))


def scale_kelly_by_price_zone(base_kelly: float, trade_price: float) -> float:
    """Scale Kelly down at extreme prices where risk/reward is worst.

    At price 0.50 (midpoint), scale=1.0 (no adjustment).
    At price 0.30 or 0.70 (zone edge), scale drops to ~0.28.
    Linear decay from mid: scale = max(0.1, 1.0 - 1.8 * distance_from_mid).
    """
    distance_from_mid = abs(trade_price - 0.5)
    scale = max(0.1, 1.0 - 1.8 * distance_from_mid)
    return base_kelly * scale


def compute_market_allowance(bankroll: float, market_fraction: float = 0.09) -> float:
    """Per-market budget: market_fraction * bankroll.

    Default 0.09 = 3 trades * 3% each (per_trade_position_fraction * max_trades_per_market).
    Each market is allocated this amount in dollars at the time trading begins.
    Individual trades are capped at allowance / max_trades_per_market.

    Examples (default 9%):
      $100  bankroll -> $9.0  per market  (~$3.0 per trade)
      $270  bankroll -> $24.3 per market  (~$8.1 per trade)
      $500  bankroll -> $45.0 per market  (~$15.0 per trade)
    """
    return market_fraction * max(bankroll, 0.0)


def compute_effective_probability(
    *,
    decision: str,
    pred_value: float,
    yes_price: float,
    edge_threshold_long: float,
    edge_threshold_short: float,
    adaptive_kelly: bool,
    kelly_p_cap: float = 0.99,
) -> tuple[float, float]:
    """Compute effective probability for Kelly sizing.

    kelly_p_cap (default 0.99): cap on p when adaptive_kelly=True.
    Set to 0.85 to prevent oversizing when model is overconfident — at p=0.85,
    price=0.80: Kelly fraction = 0.25 * 0.12 = 3% (reasonable).
    At p=0.99: Kelly fraction = 0.95 * 0.12 = 11.4% (hits cap on every trade).
    """
    if decision == "LONG":
        p = max(0.01, min(kelly_p_cap, pred_value)) if adaptive_kelly else min(0.99, yes_price + edge_threshold_long)
        return p, yes_price
    no_price = max(1e-6, 1.0 - yes_price)
    p = max(0.01, min(kelly_p_cap, 1.0 - pred_value)) if adaptive_kelly else min(0.99, no_price + edge_threshold_short)
    return p, no_price


def compute_bet_size(
    *,
    p: float,
    price: float,
    bankroll: float,
    bankroll_at_start: float,
    kelly_fraction: float,
    max_position_fraction: float,
    min_position_fraction: float = 0.0,
    model_sizing_factor: float = 1.0,
    min_bet_dollars: float = 1.0,
    min_shares: float = 5.0,
    share_rounding: float = 0.1,
    is_maker: bool = False,
) -> float:
    if price <= 0.0 or price >= 1.0:
        return 0.0
    p = float(max(0.0, min(1.0, p)))
    b = (1.0 - price) / price
    kf = (p * b - (1.0 - p)) / b
    if kf <= 0.0:
        return 0.0

    target = kf * kelly_fraction * model_sizing_factor
    suggest = target * bankroll
    max_invest = max_position_fraction * bankroll_at_start
    min_invest = max(0.0, min_position_fraction * bankroll_at_start)
    invest = min(max(suggest, min_invest), max_invest, bankroll)
    if invest <= 0.0:
        return 0.0

    shares = invest / price
    if share_rounding > 0:
        shares = round(shares / share_rounding) * share_rounding
    cost = shares * price
    # Round up to whichever minimum is larger (shares floor vs dollar floor)
    min_required = max(min_shares, min_bet_dollars / price)
    if share_rounding > 0:
        min_required = math.ceil(min_required / share_rounding) * share_rounding
    shares = max(shares, min_required)
    cost = shares * price
    if cost > bankroll:
        return 0.0
    return shares
