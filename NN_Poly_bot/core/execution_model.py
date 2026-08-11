from __future__ import annotations

from dataclasses import dataclass
import random

from NN_Poly_bot.backtesting.strategy import calculate_fee


@dataclass
class ExecutionParams:
    mode: str = "realistic"  # realistic|simple
    latency_ms_mean: float = 120.0
    latency_ms_std: float = 40.0
    partial_fill_enabled: bool = True
    partial_fill_min_ratio: float = 0.65
    slippage_bps_mean: float = 1.5
    slippage_bps_std: float = 1.0
    max_slippage_bps: float = 8.0
    taker_offset: float = 0.0  # added on top of price for taker orders (matches live execution)
    seed: int = 42


@dataclass
class EntryExecutionResult:
    filled: bool
    side: str
    fill_ratio: float
    requested_shares: float
    filled_shares: float
    executed_price: float
    fee: float
    cost: float
    reason: str = ""


@dataclass
class SettlementResult:
    payout: float
    invested: float
    fees_paid: float
    pnl: float


def _rng_from(cfg: ExecutionParams, step_seed: int | None = None) -> random.Random:
    seed = int(cfg.seed if step_seed is None else (cfg.seed + step_seed))
    return random.Random(seed)


def _apply_slippage(price: float, side: str, cfg: ExecutionParams, rng: random.Random) -> float:
    if cfg.mode != "realistic":
        return price
    slip = rng.gauss(cfg.slippage_bps_mean, cfg.slippage_bps_std)
    slip = max(-cfg.max_slippage_bps, min(cfg.max_slippage_bps, slip))
    mult = 1.0 + (slip / 10000.0)
    if side == "BUY_NO":
        # no-side contract price dynamics are still same direction for taker impact.
        mult = 1.0 + (slip / 10000.0)
    p = price * mult
    return max(1e-6, min(0.999999, p))


def execute_entry_order(
    *,
    side: str,  # BUY_YES or BUY_NO
    price: float,
    requested_shares: float,
    bankroll: float,
    is_maker: bool,
    exec_cfg: ExecutionParams,
    step_seed: int | None = None,
) -> EntryExecutionResult:
    if requested_shares <= 0.0:
        return EntryExecutionResult(False, side, 0.0, requested_shares, 0.0, price, 0.0, 0.0, "shares<=0")
    rng = _rng_from(exec_cfg, step_seed=step_seed)
    fill_ratio = 1.0
    if exec_cfg.mode == "realistic" and exec_cfg.partial_fill_enabled:
        fill_ratio = rng.uniform(exec_cfg.partial_fill_min_ratio, 1.0)
    filled_shares = requested_shares * fill_ratio
    executed_price = _apply_slippage(price, side, exec_cfg, rng)
    # Taker offset: live orders placed above mid-price to ensure fill
    if not is_maker and exec_cfg.taker_offset > 0.0:
        executed_price = min(0.999999, executed_price + exec_cfg.taker_offset)
    fee = calculate_fee(filled_shares, executed_price, is_maker=is_maker)
    cost = filled_shares * executed_price + fee
    if bankroll < cost:
        return EntryExecutionResult(False, side, fill_ratio, requested_shares, 0.0, executed_price, 0.0, 0.0, "insufficient_balance")
    return EntryExecutionResult(True, side, fill_ratio, requested_shares, filled_shares, executed_price, fee, cost, "ok")


def settle_market_position(
    *,
    resolution_yes: float,
    yes_shares: float,
    no_shares: float,
    invested_yes: float,
    invested_no: float,
    fees_paid: float,
) -> SettlementResult:
    payout = yes_shares * resolution_yes + no_shares * (1.0 - resolution_yes)
    invested = invested_yes + invested_no
    pnl = payout - invested - fees_paid
    return SettlementResult(payout=payout, invested=invested, fees_paid=fees_paid, pnl=pnl)
