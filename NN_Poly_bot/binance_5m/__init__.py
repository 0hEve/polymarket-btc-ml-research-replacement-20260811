"""binance_5m — Binance 5-minute price prediction system.

Trains a Model A (TCN-Transformer ensemble) on ~648k 5m windows extracted from
the Binance 1h tick archive, then combines with the existing 5m Poly ensemble
via a Model B (XGBoost) adaptor for improved prediction.
"""
