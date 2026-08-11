from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class FeatureSpec:
    name: str
    description: str


BASE_FEATURES: List[FeatureSpec] = [
    FeatureSpec("return_1", "1-step simple return of price/implied probability."),
    FeatureSpec("return_5", "5-step simple return."),
    FeatureSpec("return_10", "10-step simple return."),
    FeatureSpec("vol_10", "Rolling volatility of 1-step returns over 10 steps."),
    FeatureSpec("spread", "Absolute bid-ask spread from order book."),
    FeatureSpec("rel_spread", "Spread normalized by mid price."),
    FeatureSpec("ob_imbalance", "Order book imbalance using top-of-book sizes."),
]
