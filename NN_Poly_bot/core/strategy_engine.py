from __future__ import annotations

from dataclasses import dataclass
import math

from NN_Poly_bot.backtesting.strategy import evaluate_trade, calculate_fee


@dataclass
class StrategyParams:
    target_type: str
    is_maker: bool
    enforce_zone: bool
    sym_zone_min: float
    sym_zone_max: float
    edge_threshold: float
    long_edge_threshold: float
    short_edge_threshold: float
    allow_long: bool
    allow_short: bool
    max_divergence: float
    entropy_threshold: float
    long_entropy_threshold: float
    long_yes_min: float
    short_yes_max: float
    consec_required: int
    use_regime_filter: bool
    regime_yes_threshold: float
    regime_no_threshold: float
    snr_threshold: float = 0.0       # 0.0 = disabled; positive = abstain below SNR
    breakeven_margin: float = 0.0    # 0.0 = disabled; require pred to beat break-even by this margin
    taker_offset: float = 0.0        # execution cost added to break-even threshold
    conviction_floor: float = 0.03   # HOLD when |pred - 0.5| < this (model has no opinion)


@dataclass
class DecisionResult:
    decision: str
    reason: str
    entropy: float
    divergence: float
    streak_direction: str | None
    streak_count: int


def _entropy_binary(p: float) -> float:
    p_clipped = max(1e-7, min(1.0 - 1e-7, float(p)))
    return -(p_clipped * math.log(p_clipped) + (1.0 - p_clipped) * math.log(1.0 - p_clipped))


def decide_trade_action(
    *,
    pred_value: float,
    current_price: float,
    config,
    params: StrategyParams,
    streak_direction: str | None,
    streak_count: int,
    regime_yes_rate: float | None = None,
    snr: float = float("inf"),
) -> DecisionResult:
    entropy = _entropy_binary(pred_value)
    divergence = abs(current_price - pred_value)

    # SNR abstention: HOLD when ensemble disagreement is too high.
    if params.snr_threshold > 0.0 and snr < params.snr_threshold:
        return DecisionResult("HOLD", "snr_abstain", entropy, divergence, None, 0)

    # Conviction floor: HOLD when model prediction is near 0.5 (no directional opinion).
    # Covers the case where price is far from 0.5 but pred is neutral — edge gate alone
    # misses this (divergence would be large but pred is uninformative).
    if params.conviction_floor > 0.0 and abs(pred_value - 0.5) < params.conviction_floor:
        return DecisionResult("HOLD", "conviction_floor", entropy, divergence, None, 0)

    if params.enforce_zone and not (params.sym_zone_min <= current_price <= params.sym_zone_max):
        return DecisionResult("HOLD", "zone", entropy, divergence, None, 0)

    if entropy > params.entropy_threshold:
        return DecisionResult("HOLD", "entropy", entropy, divergence, None, 0)

    decision = evaluate_trade(
        pred_value,
        current_price,
        config,
        target_type=params.target_type,
        is_maker=params.is_maker,
        edge_threshold=params.edge_threshold,
        long_edge_threshold=params.long_edge_threshold,
        short_edge_threshold=params.short_edge_threshold,
        max_divergence=params.max_divergence,
    )
    if decision == "HOLD":
        return DecisionResult("HOLD", "edge", entropy, divergence, None, 0)

    # Break-even accuracy gate: require model confidence to exceed break-even + fees + margin.
    # fee_cost: Polymarket taker fee + execution cost per share.
    # At YES=0.75: need 75% + fees + margin accuracy to break even.
    if params.breakeven_margin > 0.0:
        fee_cost = calculate_fee(shares=1.0, price=current_price, is_maker=params.is_maker) + params.taker_offset
        if decision == "LONG":
            breakeven_acc = current_price + fee_cost
            if pred_value < breakeven_acc + params.breakeven_margin:
                return DecisionResult("HOLD", "breakeven_gate", entropy, divergence, None, 0)
        elif decision == "SHORT":
            no_price = 1.0 - current_price
            breakeven_acc = no_price + fee_cost
            if (1.0 - pred_value) < breakeven_acc + params.breakeven_margin:
                return DecisionResult("HOLD", "breakeven_gate", entropy, divergence, None, 0)

    if decision == "LONG" and not params.allow_long:
        return DecisionResult("HOLD", "long_disabled", entropy, divergence, None, 0)
    if decision == "SHORT" and not params.allow_short:
        return DecisionResult("HOLD", "short_disabled", entropy, divergence, None, 0)

    if decision == "LONG" and entropy > params.long_entropy_threshold:
        return DecisionResult("HOLD", "long_entropy", entropy, divergence, None, 0)

    if decision == "LONG" and params.long_yes_min > 0.0 and current_price < params.long_yes_min:
        return DecisionResult("HOLD", "long_consensus", entropy, divergence, None, 0)

    if decision == "SHORT" and params.short_yes_max < 1.0 and current_price > params.short_yes_max:
        return DecisionResult("HOLD", "short_consensus", entropy, divergence, None, 0)

    next_dir = streak_direction
    next_count = streak_count
    if params.consec_required > 1:
        if streak_direction == decision:
            next_count += 1
        else:
            next_dir = decision
            next_count = 1
        if next_count < params.consec_required:
            return DecisionResult("HOLD", "consecutive", entropy, divergence, next_dir, next_count)

    if params.use_regime_filter and regime_yes_rate is not None:
        if decision == "SHORT" and regime_yes_rate > params.regime_yes_threshold:
            return DecisionResult("HOLD", "regime_short_block", entropy, divergence, next_dir, next_count)
        if decision == "LONG" and regime_yes_rate < params.regime_no_threshold:
            return DecisionResult("HOLD", "regime_long_block", entropy, divergence, next_dir, next_count)

    return DecisionResult(decision, "pass", entropy, divergence, next_dir, next_count)
