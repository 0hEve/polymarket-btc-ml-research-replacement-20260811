from __future__ import annotations

from dataclasses import dataclass

from NN_Poly_bot.config.env import Config


@dataclass(frozen=True)
class SymmetricTradingParams:
    edge_threshold: float
    long_edge_threshold: float
    short_edge_threshold: float
    entropy_threshold: float
    long_entropy_threshold: float
    consensus_margin: float
    long_yes_min: float
    short_yes_max: float


def resolve_symmetric_trading_params(
    config: Config,
    *,
    strict: bool = True,
) -> SymmetricTradingParams:
    """
    Resolve trade-threshold params under a strict symmetric contract.

    Project policy: directional tuning is disallowed. If strict=True, this
    raises when config contains directional asymmetry.
    """
    bt = config.raw.get("backtest", {})
    enforce = bool(bt.get("enforce_symmetric_tuning", True))
    if strict and not enforce:
        raise RuntimeError(
            "Asymmetric tuning is disabled by policy. "
            "Set backtest.enforce_symmetric_tuning=true."
        )

    edge = float(bt.get("edge_threshold", 0.10))
    entropy = float(bt.get("entropy_threshold", 0.68))
    consensus_margin = float(bt.get("consensus_margin", 0.0))

    cfg_long_edge = float(bt.get("long_edge_threshold", edge))
    cfg_short_edge = float(bt.get("short_edge_threshold", edge))
    cfg_long_entropy = float(bt.get("long_entropy_threshold", entropy))

    if strict and (
        abs(cfg_long_edge - edge) > 1e-12
        or abs(cfg_short_edge - edge) > 1e-12
        or abs(cfg_long_edge - cfg_short_edge) > 1e-12
    ):
        raise RuntimeError(
            "Directional edge thresholds are not allowed. "
            "Use only backtest.edge_threshold (single symmetric edge)."
        )
    if strict and abs(cfg_long_entropy - entropy) > 1e-12:
        raise RuntimeError(
            "Directional entropy thresholds are not allowed. "
            "Use only backtest.entropy_threshold."
        )

    _default_long_yes_min = 0.5 + consensus_margin
    _default_short_yes_max = 0.5 - consensus_margin
    long_yes_min = max(0.0, min(1.0, float(bt.get("long_yes_min", _default_long_yes_min))))
    short_yes_max = max(0.0, min(1.0, float(bt.get("short_yes_max", _default_short_yes_max))))
    return SymmetricTradingParams(
        edge_threshold=edge,
        long_edge_threshold=edge,
        short_edge_threshold=edge,
        entropy_threshold=entropy,
        long_entropy_threshold=entropy,
        consensus_margin=consensus_margin,
        long_yes_min=long_yes_min,
        short_yes_max=short_yes_max,
    )
