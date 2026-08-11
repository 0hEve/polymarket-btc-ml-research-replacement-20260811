from __future__ import annotations
from NN_Poly_bot.config.env import Config
from NN_Poly_bot.core.symmetry import resolve_symmetric_trading_params

def calculate_fee(shares: float, price: float, is_maker: bool = False) -> float:
    """
    Polymarket dynamic taker fee formula for 5-minute crypto markets.
    """
    if is_maker:
        return 0.0

    # Base formula from Polymarket docs
    raw_fee = shares * 0.25 * ((price * (1.0 - price)) ** 2)

    # Polymarket rounds this fee to 4 decimal places with a minimum of 0.0001
    fee = round(raw_fee, 4)
    return max(0.0001, fee) if fee > 0 else 0.0

def evaluate_trade(
    predicted_return: float,
    current_price: float,
    config: Config,
    target_type: str | None = None,
    is_maker: bool = False,
    edge_threshold: float | None = None,
    long_edge_threshold: float | None = None,
    short_edge_threshold: float | None = None,
    max_divergence: float | None = None,
) -> str:
    """
    Direction-aware evaluate_trade with optional per-direction thresholds.

    LONG  when fee + long_edge_threshold  < pred_prob - current_price < max_divergence
    SHORT when fee + short_edge_threshold < current_price - pred_prob < max_divergence

    max_divergence caps the signal: high-divergence trades (overconfident or noise) are skipped.
    Sweet spot: divergence in [edge_threshold, max_divergence].
    """
    fee_per_share = calculate_fee(shares=1.0, price=current_price, is_maker=is_maker)
    sym = resolve_symmetric_trading_params(config, strict=True)
    if edge_threshold is None:
        edge_threshold = sym.edge_threshold
    if long_edge_threshold is None:
        long_edge_threshold = sym.long_edge_threshold
    if short_edge_threshold is None:
        short_edge_threshold = sym.short_edge_threshold
    if max_divergence is None:
        max_divergence = float(config.raw.get("backtest", {}).get("max_divergence_threshold",
                                                                   float("inf")))

    t = target_type or config.raw.get("target_type", "regression")
    if t == "resolution":
        pred_prob = float(predicted_return)
        edge_yes = pred_prob - current_price
        edge_no  = current_price - pred_prob
        req_long = fee_per_share + float(long_edge_threshold)
        req_short = fee_per_share + float(short_edge_threshold)
        if edge_yes > req_long and edge_yes <= max_divergence:
            return "LONG"
        if edge_no > req_short and edge_no <= max_divergence:
            return "SHORT"
        return "HOLD"
    # regression: predicted_return is cents delta per share
    expected_profit = predicted_return / 100.0
    if expected_profit > fee_per_share + edge_threshold:
        return "LONG"
    if expected_profit < -(fee_per_share + edge_threshold):
        return "SHORT"
    return "HOLD"
