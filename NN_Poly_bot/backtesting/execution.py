from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


def calculate_fee(shares: float, price: float, is_maker: bool = False) -> float:
    """
    Polymarket taker fee formula for 5-minute crypto markets.

    fee = shares * 0.25 * (price * (1 - price))^2
    - Maker orders: 0 fee.
    - Taker orders: fee rounded to 4 decimal places with minimum of 0.0001.
    """
    if is_maker or shares == 0.0:
        return 0.0

    raw_fee = float(shares) * 0.25 * ((float(price) * (1.0 - float(price))) ** 2)
    # Polymarket applies 4-decimal rounding with minimum 0.0001 for non-zero fees
    rounded = round(raw_fee, 4)
    if 0.0 < rounded < 0.0001:
        return 0.0001
    return rounded


@dataclass
class ExecutionResult:
    pnl: float
    fees: float
    bankroll_after: float


def simulate_trade(
    bankroll: float,
    direction: float,
    stake_fraction: float,
    realized_return: float,
    taker_price: float,
) -> ExecutionResult:
    """
    Simple execution model for backtesting:
    - Uses a fraction of current bankroll as stake (dollars).
    - Fee uses Polymarket formula: fee = shares * 0.25 * (price*(1-price))^2
      where shares = stake/price (number of contracts), so fee is in USDC.
    - Updates bankroll with realized return minus fees.
    """
    stake = bankroll * stake_fraction
    gross_pnl = stake * realized_return * direction
    # Formula expects NUMBER OF SHARES, not dollar stake: shares = stake / price
    safe_price = max(float(taker_price), 1e-9)
    shares = abs(stake) / safe_price
    fee = calculate_fee(shares, taker_price, is_maker=False)
    pnl = gross_pnl - fee
    new_bankroll = bankroll + pnl
    return ExecutionResult(pnl=pnl, fees=fee, bankroll_after=new_bankroll)
