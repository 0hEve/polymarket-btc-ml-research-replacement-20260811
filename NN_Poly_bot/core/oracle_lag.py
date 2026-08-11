"""
oracle_lag.py — Structural oracle lag signal for Polymarket BTC 5-minute markets.

Polymarket BTC markets resolve against the Chainlink Data Streams oracle.
Chainlink updates every ~10-30 seconds or on 0.5% deviation. Binance spot
moves continuously. When BTC spot has moved significantly since the market's
Price-to-Beat (PTB) was recorded and little time remains, the resolution
direction is highly predictable regardless of the NN model.

This module computes the oracle lag signal. Thresholds require empirical
calibration from historical data before use in live trading (see Phase 0
in the rewrite plan: analysis/diagnostic.py).

Usage (once calibrated):
    result = compute_oracle_lag(btc_spot, ptb_price, yes_price, time_remaining_s)
    if result and result.confidence > 0.70 and result.market_mispricing > 0.05:
        # Execute Tier 2 oracle lag trade
        ...
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Empirical thresholds (calibrate from historical data via analysis/diagnostic.py)
# These defaults are conservative starting points — validate before live use.
# ---------------------------------------------------------------------------

# Minimum |btc_delta| % to consider an oracle lag signal valid
DEFAULT_MIN_DELTA_PCT: float = 0.15  # 0.15% minimum BTC move from PTB

# Minimum seconds remaining in the market to bother trading
DEFAULT_MIN_TIME_REMAINING_S: float = 10.0  # don't trade in last 10s (can't execute)

# Maximum seconds remaining — oracle lag is most reliable near market close
DEFAULT_MAX_TIME_REMAINING_S: float = 120.0  # only useful in last 2 minutes

# Minimum mispricing (fair_price - market_price) to trade — must cover fees
DEFAULT_MIN_MISPRICING: float = 0.04  # must exceed fees + spread


@dataclass
class OracleLagResult:
    """Output of compute_oracle_lag().

    direction:          "UP" (BTC moved up from PTB) or "DOWN"
    btc_delta_pct:      (btc_spot - ptb_price) / ptb_price as a percentage
    time_remaining_s:   seconds until market closes
    confidence:         estimated accuracy [0.5, 1.0] based on delta size + time
    fair_yes_price:     estimated fair YES price given the delta
    market_yes_price:   current YES market price
    market_mispricing:  how far market is from fair price (positive = opportunity)
    """
    direction: str
    btc_delta_pct: float
    time_remaining_s: float
    confidence: float
    fair_yes_price: float
    market_yes_price: float
    market_mispricing: float


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def compute_oracle_lag(
    btc_spot: float,
    ptb_price: float,
    yes_price: float,
    time_remaining_s: float,
    *,
    min_delta_pct: float = DEFAULT_MIN_DELTA_PCT,
    min_time_remaining_s: float = DEFAULT_MIN_TIME_REMAINING_S,
    max_time_remaining_s: float = DEFAULT_MAX_TIME_REMAINING_S,
    min_mispricing: float = DEFAULT_MIN_MISPRICING,
    delta_scale: float = 15.0,   # logistic scale factor for fair_price (calibrate from data)
) -> Optional[OracleLagResult]:
    """Compute oracle lag signal.

    Returns None if conditions are not met (no signal) or if inputs are invalid.

    Args:
        btc_spot:           Current Binance BTC spot price (USDT)
        ptb_price:          Chainlink Price-to-Beat at market open (USDT)
        yes_price:          Current Polymarket YES price [0, 1]
        time_remaining_s:   Seconds until market closes
        min_delta_pct:      Minimum |btc_delta| % to trigger signal (default 0.15%)
        min_time_remaining_s: Don't trade below this (can't execute)
        max_time_remaining_s: Only useful in second half of market
        min_mispricing:     Minimum fair_price - market_price gap required
        delta_scale:        Logistic sharpness for fair_price estimate (calibrate)

    Returns:
        OracleLagResult if a valid oracle lag signal exists, else None.
    """
    if ptb_price <= 0 or btc_spot <= 0 or yes_price <= 0 or yes_price >= 1:
        return None

    if not (min_time_remaining_s <= time_remaining_s <= max_time_remaining_s):
        return None

    btc_delta = (btc_spot - ptb_price) / ptb_price
    btc_delta_pct = btc_delta * 100.0

    if abs(btc_delta_pct) < min_delta_pct:
        return None  # BTC hasn't moved enough from oracle baseline

    direction = "UP" if btc_delta > 0 else "DOWN"

    # Estimate fair YES price: sigmoid of (delta * scale_factor)
    # If BTC moved UP from PTB, YES resolution probability increases.
    # delta_scale converts btc_delta_pct to a logit — calibrate from data.
    # At |delta|=0.15%: logit = 0.15 * 15 = 2.25 -> sigmoid = 0.904 (strong)
    # At |delta|=0.10%: logit = 0.10 * 15 = 1.50 -> sigmoid = 0.818 (moderate)
    # These will need empirical recalibration from Phase 0 historical backtest.
    logit = btc_delta * 100.0 * (delta_scale / 100.0) * 15.0
    fair_yes = _sigmoid(logit)  # probability of YES resolution

    # Market mispricing: how far the current YES price is from fair value
    # For UP direction: we'd buy YES (if fair > market = opportunity)
    # For DOWN direction: we'd buy NO, so mispricing = fair_no - market_no
    #                    = (1 - fair_yes) - (1 - yes_price) = yes_price - fair_yes
    if direction == "UP":
        mispricing = fair_yes - yes_price
    else:
        mispricing = (1.0 - fair_yes) - (1.0 - yes_price)  # = yes_price - fair_yes

    if mispricing < min_mispricing:
        return None  # Market has already priced in the BTC move

    # Confidence: scales with |delta| and inverse time remaining
    # Large delta + little time = high confidence (oracle must update soon)
    # Small delta + lots of time = low confidence (oracle may not update)
    time_factor = max(0.0, 1.0 - time_remaining_s / max_time_remaining_s)
    delta_factor = min(1.0, abs(btc_delta_pct) / (min_delta_pct * 3.0))
    # Base accuracy at threshold ~65%, scaling up to ~85% at 3x threshold
    confidence = 0.65 + 0.20 * time_factor * delta_factor

    return OracleLagResult(
        direction=direction,
        btc_delta_pct=btc_delta_pct,
        time_remaining_s=time_remaining_s,
        confidence=confidence,
        fair_yes_price=fair_yes,
        market_yes_price=yes_price,
        market_mispricing=mispricing,
    )


def oracle_lag_trade_direction(result: OracleLagResult) -> str:
    """Convert oracle lag result to trade direction string.

    Returns "LONG" (buy YES), "SHORT" (buy NO), or "HOLD".
    """
    if result.direction == "UP" and result.market_mispricing > 0:
        return "LONG"
    if result.direction == "DOWN" and result.market_mispricing > 0:
        return "SHORT"
    return "HOLD"
