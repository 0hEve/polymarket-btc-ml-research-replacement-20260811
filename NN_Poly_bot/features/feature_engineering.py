from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def add_basic_features(df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    out = df.copy()

    if price_col not in out.columns:
        for alt in ("last_price", "implied_prob", "midpoint", "p_yes"):
            if alt in out.columns:
                price_col = alt
                break

    if price_col not in out.columns:
        raise ValueError("No suitable price column found for feature engineering.")

    out[price_col] = out[price_col].astype(float)

    # ------------------------------------------------------------------ #
    # PRICE-LEVEL FEATURES — the strongest signal for binary resolution.  #
    # YES markets average p_yes ≈ 0.55 vs NO markets ≈ 0.47 early on.   #
    # These were previously excluded, crippling the model.                #
    # ------------------------------------------------------------------ #
    p = out[price_col].astype(float)
    out["price_level"] = p
    out["price_dist_mid"] = (p - 0.5).abs()
    p_clamped = p.clip(0.02, 0.98)
    out["log_odds"] = np.log(p_clamped / (1.0 - p_clamped))

    # ------------------------------------------------------------------ #
    # TRIGGER SIDE (order flow) — encodes who is aggressing.              #
    # ------------------------------------------------------------------ #
    if "trigger_side" in out.columns:
        out["trigger_yes"] = (
            out["trigger_side"].astype(str).str.strip().str.lower() == "yes"
        ).astype(float)
        if "market_slug" in out.columns:
            grp_ts = out.groupby("market_slug", sort=False)
            out["trigger_yes_frac_10"] = grp_ts["trigger_yes"].transform(
                lambda s: s.rolling(10, min_periods=1).mean()
            ).fillna(0.5)
            out["trigger_yes_frac_30"] = grp_ts["trigger_yes"].transform(
                lambda s: s.rolling(30, min_periods=1).mean()
            ).fillna(0.5)
        else:
            out["trigger_yes_frac_10"] = out["trigger_yes"].rolling(10, min_periods=1).mean().fillna(0.5)
            out["trigger_yes_frac_30"] = out["trigger_yes"].rolling(30, min_periods=1).mean().fillna(0.5)

    # ------------------------------------------------------------------ #
    # RETURN / VOLATILITY / MOMENTUM — per market to avoid cross-leakage #
    # ------------------------------------------------------------------ #
    if "market_slug" in out.columns:
        grp = out.groupby("market_slug", sort=False)
        out["return_1"] = grp[price_col].transform(lambda s: s.pct_change().fillna(0.0))
        out["return_5"] = grp[price_col].transform(lambda s: s.pct_change(5).fillna(0.0))
        out["return_10"] = grp[price_col].transform(lambda s: s.pct_change(10).fillna(0.0))
        out["return_30"] = grp[price_col].transform(lambda s: s.pct_change(30).fillna(0.0))
        out["vol_10"] = grp["return_1"].transform(
            lambda s: s.rolling(10, min_periods=3).std().fillna(0.0)
        )
        out["vol_30"] = grp["return_1"].transform(
            lambda s: s.rolling(30, min_periods=5).std().fillna(0.0)
        )
        out["momentum_10"] = grp[price_col].transform(
            lambda s: s.diff(10).fillna(0.0)
        )
        out["momentum_30"] = grp[price_col].transform(
            lambda s: s.diff(30).fillna(0.0)
        )
    else:
        out["return_1"] = out[price_col].pct_change().fillna(0.0)
        out["return_5"] = out[price_col].pct_change(5).fillna(0.0)
        out["return_10"] = out[price_col].pct_change(10).fillna(0.0)
        out["return_30"] = out[price_col].pct_change(30).fillna(0.0)
        out["vol_10"] = out["return_1"].rolling(10, min_periods=3).std().fillna(0.0)
        out["vol_30"] = out["return_1"].rolling(30, min_periods=5).std().fillna(0.0)
        out["momentum_10"] = out[price_col].diff(10).fillna(0.0)
        out["momentum_30"] = out[price_col].diff(30).fillna(0.0)

    # TIME ELAPSED FRACTION — critical context feature
    # "How far through this 5-minute market are we?"
    if "market_slug" in out.columns and "t" in out.columns:
        market_duration = 300_000.0  # 300,000 ms = 5 minutes

        def _start_sec(slug: str) -> float:
            try:
                return float(str(slug).split("-")[-1])
            except (ValueError, IndexError):
                return 0.0

        t_val = out["t"].astype(float)
        if t_val.max() < 1e7:
            # t is relative offset in ms from market start
            out["time_elapsed_frac"] = (t_val / market_duration).clip(0.0, 1.0)
        else:
            # t is absolute ms; subtract market start
            start_ms = out["market_slug"].map(_start_sec) * 1000.0
            out["time_elapsed_frac"] = ((t_val - start_ms) / market_duration).clip(
                0.0, 1.0
            )
        out["time_remaining_frac"] = 1.0 - out["time_elapsed_frac"]

    # ------------------------------------------------------------------ #
    # ORDER BOOK FEATURES                                                  #
    # ------------------------------------------------------------------ #
    best_bid_cols = [c for c in out.columns if "best_bid" in c]
    best_ask_cols = [c for c in out.columns if "best_ask" in c]
    if best_bid_cols and best_ask_cols:
        bb = out[best_bid_cols[0]].astype(float)
        ba = out[best_ask_cols[0]].astype(float)
        out["spread"] = (ba - bb).clip(lower=0.0).fillna(0.0)
        out["mid_from_book"] = (ba + bb) / 2.0
        out["rel_spread"] = (
            out["spread"] / out["mid_from_book"].replace(0, np.nan)
        ).fillna(0.0)

    bid_size_cols = [c for c in out.columns if c == "bid_size_1"]
    ask_size_cols = [c for c in out.columns if c == "ask_size_1"]
    if bid_size_cols and ask_size_cols:
        bs = out[bid_size_cols[0]].astype(float).fillna(0.0)
        asz = out[ask_size_cols[0]].astype(float).fillna(0.0)
        denom = (bs + asz).replace(0, np.nan)
        out["ob_imbalance"] = ((bs - asz) / denom).fillna(0.0)

    # Multi-level depth features (from loader.py enrichment)
    if "total_bid_depth" in out.columns and "total_ask_depth" in out.columns:
        tbd = out["total_bid_depth"].astype(float).fillna(0.0)
        tad = out["total_ask_depth"].astype(float).fillna(0.0)
        depth_total = (tbd + tad).replace(0, np.nan)
        out["depth_ratio"] = (tbd / depth_total).fillna(0.5)
        # Normalize depths by log to reduce extreme values
        out["log_bid_depth"] = np.log1p(tbd)
        out["log_ask_depth"] = np.log1p(tad)

    # ------------------------------------------------------------------ #
    # ADVANCED MICROSTRUCTURE FEATURES                                     #
    # ------------------------------------------------------------------ #

    # Order flow imbalance rate of change
    if "ob_imbalance" in out.columns:
        if "market_slug" in out.columns:
            out["ob_imbalance_roc_5"] = out.groupby("market_slug", sort=False)["ob_imbalance"].transform(
                lambda s: s.diff(5).fillna(0.0)
            )
        else:
            out["ob_imbalance_roc_5"] = out["ob_imbalance"].diff(5).fillna(0.0)

    # Depth decay ratio: level-3 depth / level-1 depth
    if "bid_depth_3" in out.columns and "bid_size_1" in out.columns:
        bd3 = out["bid_depth_3"].astype(float).fillna(0.0)
        bs1 = out["bid_size_1"].astype(float).fillna(0.0)
        out["bid_depth_decay"] = (bd3 / bs1.replace(0, np.nan)).fillna(1.0)
    if "ask_depth_3" in out.columns and "ask_size_1" in out.columns:
        ad3 = out["ask_depth_3"].astype(float).fillna(0.0)
        as1 = out["ask_size_1"].astype(float).fillna(0.0)
        out["ask_depth_decay"] = (ad3 / as1.replace(0, np.nan)).fillna(1.0)

    # Tick intensity: ticks per time unit (rolling count)
    if "market_slug" in out.columns:
        out["tick_intensity_10"] = out.groupby("market_slug", sort=False)[price_col].transform(
            lambda s: s.rolling(10, min_periods=1).count()
        ).fillna(1.0)
    else:
        out["tick_intensity_10"] = out[price_col].rolling(10, min_periods=1).count().fillna(1.0)

    # Spread velocity
    if "spread" in out.columns:
        if "market_slug" in out.columns:
            out["spread_velocity"] = out.groupby("market_slug", sort=False)["spread"].transform(
                lambda s: s.diff().fillna(0.0)
            )
        else:
            out["spread_velocity"] = out["spread"].diff().fillna(0.0)

    # ------------------------------------------------------------------ #
    # OB DYNAMICS — changes in order book over time (most predictive)     #
    # Captures: smart money adding/removing orders at best levels         #
    # ------------------------------------------------------------------ #

    # Log-depth change: how is total liquidity evolving over last 5 ticks?
    # Positive = liquidity growing (market-maker confidence); Negative = thinning (uncertainty)
    if "log_bid_depth" in out.columns and "log_ask_depth" in out.columns:
        if "market_slug" in out.columns:
            grp_ob = out.groupby("market_slug", sort=False)
            out["bid_depth_delta_5"] = grp_ob["log_bid_depth"].transform(
                lambda s: s.diff(5).fillna(0.0)
            )
            out["ask_depth_delta_5"] = grp_ob["log_ask_depth"].transform(
                lambda s: s.diff(5).fillna(0.0)
            )
            # Net OB flow: bid depth growth minus ask depth growth
            # Positive = more buy-side liquidity added than sell → bullish OB dynamic
            out["net_ob_flow_5"] = out["bid_depth_delta_5"] - out["ask_depth_delta_5"]
        else:
            out["bid_depth_delta_5"] = out["log_bid_depth"].diff(5).fillna(0.0)
            out["ask_depth_delta_5"] = out["log_ask_depth"].diff(5).fillna(0.0)
            out["net_ob_flow_5"] = out["bid_depth_delta_5"] - out["ask_depth_delta_5"]

    # Price acceleration: second derivative (are price moves accelerating or decelerating?)
    # Decelerating momentum after a move = potential reversal (key for anti-correlated model)
    if "return_1" in out.columns:
        if "market_slug" in out.columns:
            out["price_accel"] = out.groupby("market_slug", sort=False)["return_1"].transform(
                lambda s: s.diff().fillna(0.0)
            )
        else:
            out["price_accel"] = out["return_1"].diff().fillna(0.0)

    # Spread regime: current spread vs 30-tick rolling baseline
    # High spread = wide market = uncertainty → often precedes reversion
    if "spread" in out.columns:
        if "market_slug" in out.columns:
            spread_baseline = out.groupby("market_slug", sort=False)["spread"].transform(
                lambda s: s.rolling(30, min_periods=3).mean().bfill().fillna(s.mean())
            )
        else:
            spread_baseline = out["spread"].rolling(30, min_periods=3).mean().bfill()
        spread_baseline = spread_baseline.replace(0, np.nan)
        out["spread_regime"] = (out["spread"] / spread_baseline).fillna(1.0).clip(0.0, 5.0)

    # Cumulative order-flow pressure over last 10 ticks: sum of (trigger_yes * 2 - 1)
    # +1 if YES trade, -1 if NO trade — running imbalance of aggressor direction
    if "trigger_yes" in out.columns:
        signed_flow = out["trigger_yes"] * 2.0 - 1.0  # +1 / -1
        if "market_slug" in out.columns:
            out["cum_flow_10"] = out.groupby("market_slug", sort=False)["trigger_yes"].transform(
                lambda s: (s * 2.0 - 1.0).rolling(10, min_periods=1).sum()
            ).fillna(0.0)
        else:
            out["cum_flow_10"] = signed_flow.rolling(10, min_periods=1).sum().fillna(0.0)

    # ------------------------------------------------------------------ #
    # TRUE ORDER FLOW IMBALANCE (OFI) — captures the FLOW, not the STATE #
    # Delta(bid_depth) - Delta(ask_depth) over 1/5/10 ticks.             #
    # Smart money entering creates a directional delta in book state.    #
    # ------------------------------------------------------------------ #
    if "total_bid_depth" in out.columns and "total_ask_depth" in out.columns:
        _tbd = out["total_bid_depth"].astype(float).fillna(0.0)
        _tad = out["total_ask_depth"].astype(float).fillna(0.0)
        if "market_slug" in out.columns:
            grp_ofi = out.groupby("market_slug", sort=False)
            _bd1 = grp_ofi["total_bid_depth"].transform(lambda s: s.diff(1).fillna(0.0))
            _ad1 = grp_ofi["total_ask_depth"].transform(lambda s: s.diff(1).fillna(0.0))
            _bd5 = grp_ofi["total_bid_depth"].transform(lambda s: s.diff(5).fillna(0.0))
            _ad5 = grp_ofi["total_ask_depth"].transform(lambda s: s.diff(5).fillna(0.0))
            _bd10 = grp_ofi["total_bid_depth"].transform(lambda s: s.diff(10).fillna(0.0))
            _ad10 = grp_ofi["total_ask_depth"].transform(lambda s: s.diff(10).fillna(0.0))
        else:
            _bd1 = _tbd.diff(1).fillna(0.0)
            _ad1 = _tad.diff(1).fillna(0.0)
            _bd5 = _tbd.diff(5).fillna(0.0)
            _ad5 = _tad.diff(5).fillna(0.0)
            _bd10 = _tbd.diff(10).fillna(0.0)
            _ad10 = _tad.diff(10).fillna(0.0)
        out["ofi_1"] = _bd1 - _ad1
        out["ofi_5"] = _bd5 - _ad5
        out["ofi_10"] = _bd10 - _ad10

    # ------------------------------------------------------------------ #
    # VPIN — Volume-synchronized Probability of Informed Trading          #
    # Normalized signed aggressor flow: captures directional pressure.    #
    # Positive = net YES aggression, negative = net NO aggression.        #
    # ------------------------------------------------------------------ #
    if "trigger_yes" in out.columns:
        if "market_slug" in out.columns:
            out["vpin_10"] = out.groupby("market_slug", sort=False)["trigger_yes"].transform(
                lambda s: (s * 2.0 - 1.0).rolling(10, min_periods=3).sum() / 10.0
            ).fillna(0.0)
            out["vpin_20"] = out.groupby("market_slug", sort=False)["trigger_yes"].transform(
                lambda s: (s * 2.0 - 1.0).rolling(20, min_periods=5).sum() / 20.0
            ).fillna(0.0)
        else:
            _signed = out["trigger_yes"] * 2.0 - 1.0
            out["vpin_10"] = (_signed.rolling(10, min_periods=3).sum() / 10.0).fillna(0.0)
            out["vpin_20"] = (_signed.rolling(20, min_periods=5).sum() / 20.0).fillna(0.0)

    # ------------------------------------------------------------------ #
    # DEPTH ASYMMETRY — bid share of total depth at each level            #
    # Level-by-level asymmetry reveals where informed orders are hiding.  #
    # ------------------------------------------------------------------ #
    if "bid_size_1" in out.columns and "ask_size_1" in out.columns:
        _bs1 = out["bid_size_1"].astype(float).fillna(0.0)
        _as1 = out["ask_size_1"].astype(float).fillna(0.0)
        _total_l1 = (_bs1 + _as1).replace(0, np.nan)
        out["depth_asym_l1"] = (_bs1 / _total_l1).fillna(0.5)

    if "bid_depth_3" in out.columns and "ask_depth_3" in out.columns:
        _bd3 = out["bid_depth_3"].astype(float).fillna(0.0)
        _ad3 = out["ask_depth_3"].astype(float).fillna(0.0)
        _total_l3 = (_bd3 + _ad3).replace(0, np.nan)
        out["depth_asym_l3"] = (_bd3 / _total_l3).fillna(0.5)

    required_cols = [price_col]
    if "return_1" in out.columns:
        required_cols.append("return_1")
    out = out.dropna(subset=required_cols).reset_index(drop=True)
    return out


def add_time_grid_features(grid_df: pd.DataFrame, slug: str | None = None) -> pd.DataFrame:
    """
    Compute rolling/derived features on a time-grid DataFrame
    (output of build_time_grid_for_slug).

    Input must have columns: poly_vwap, poly_buy_count, poly_tick_count,
    btc_vwap, btc_volume, btc_buy_volume, btc_tick_count,
    ob_imbalance, spread, log_bid_depth, log_ask_depth,
    depth_ratio, rel_spread, time_elapsed_frac, time_remaining_frac, btc_delta.

    Args:
        grid_df: Pre-resampled time-grid DataFrame.
        slug:    Market slug (e.g. "btc-updown-5m-1773012600"). When provided, the
                 UTC timestamp suffix is parsed to compute time-of-day features.
                 Pass None to zero-fill these columns (feature set stays consistent).

    Adds derived features:
      poly_delta, poly_return_1, poly_return_3, poly_vol_5,
      poly_buy_ratio_1, poly_buy_ratio_5, poly_tick_intensity,
      btc_return_1, btc_return_3, btc_vol_5, btc_vol_10,
      btc_buy_ratio, btc_volume_norm, btc_tick_intensity,
      ob_imbalance_roc_5,
      hour_utc_sin, hour_utc_cos, dow_sin, dow_cos  (time-of-day, anti-overfitting cyclical)

    Raw price columns (poly_vwap, btc_vwap) are retained in grid but
    excluded at training time via _PRICE_EXCLUDE.
    """
    import math as _math
    out = grid_df.copy()

    # ---- Polymarket derived features ----
    if "poly_vwap" in out.columns:
        p = out["poly_vwap"].astype(float)
        first_vwap = float(p.iloc[0]) if len(p) > 0 else 0.5
        out["poly_delta"] = p - first_vwap
        out["poly_return_1"] = p.diff(1).fillna(0.0)
        out["poly_return_3"] = p.diff(3).fillna(0.0)
        out["poly_vol_5"] = out["poly_return_1"].rolling(5, min_periods=1).std().fillna(0.0)

    if "poly_buy_count" in out.columns and "poly_tick_count" in out.columns:
        tc = out["poly_tick_count"].astype(float).replace(0, np.nan)
        out["poly_buy_ratio_1"] = (out["poly_buy_count"].astype(float) / tc).fillna(0.5)
        out["poly_buy_ratio_5"] = out["poly_buy_ratio_1"].rolling(5, min_periods=1).mean().fillna(0.5)

    if "poly_tick_count" in out.columns:
        out["poly_tick_intensity"] = np.log1p(out["poly_tick_count"].astype(float))

    # ---- Binance derived features ----
    if "btc_vwap" in out.columns:
        bv = out["btc_vwap"].astype(float)
        out["btc_return_1"] = bv.diff(1).fillna(0.0)
        out["btc_return_3"] = bv.diff(3).fillna(0.0)
        out["btc_vol_5"] = out["btc_return_1"].rolling(5, min_periods=1).std().fillna(0.0)
        out["btc_vol_10"] = out["btc_return_1"].rolling(10, min_periods=1).std().fillna(0.0)

    if "btc_buy_volume" in out.columns and "btc_volume" in out.columns:
        tv = out["btc_volume"].astype(float).replace(0, np.nan)
        out["btc_buy_ratio"] = (out["btc_buy_volume"].astype(float) / tv).fillna(0.5)

    if "btc_volume" in out.columns:
        out["btc_volume_norm"] = np.log1p(out["btc_volume"].astype(float))

    if "btc_tick_count" in out.columns:
        out["btc_tick_intensity"] = np.log1p(out["btc_tick_count"].astype(float))

    # ---- OB derived feature ----
    if "ob_imbalance" in out.columns:
        out["ob_imbalance_roc_5"] = out["ob_imbalance"].astype(float).diff(5).fillna(0.0)

    # ---- Poly-BTC divergence features (Phase 4) ----
    # Captures the latency between Binance price moving and Polymarket catching up.
    # When BTC drops sharply but Polymarket price hasn't moved, this spikes — the NN
    # can learn to fire only when this divergence is present (true latency arbitrage).
    if "btc_delta" in out.columns and "poly_delta" in out.columns:
        out["poly_btc_divergence"] = out["btc_delta"].astype(float) - out["poly_delta"].astype(float)
        out["poly_btc_divergence_abs"] = out["poly_btc_divergence"].abs()
        out["divergence_roc_3"] = out["poly_btc_divergence"].diff(3).fillna(0.0)

    # ---- Price extremity feature (Phase 4) ----
    # Encodes how far the current price is from the mid (0.5).
    # High extremity = bad risk/reward; helps model learn to avoid extreme prices.
    if "poly_vwap" in out.columns:
        _p_ext = out["poly_vwap"].astype(float).clip(0.01, 0.99)
        out["price_extremity"] = (_p_ext - 0.5).abs() * 2.0

    # ---- Time-of-day features (Tier 3 — cyclical encoding, no label leakage) ----
    # Derived from market start timestamp in slug (known before any resolution).
    # Cyclical sin/cos avoids arbitrary hour-bucket overfitting.
    # Zero-filled when slug is unavailable so feature columns stay consistent.
    if slug is not None:
        try:
            import datetime as _datetime
            _ts_sec = float(str(slug).split("-")[-1])
            _dt_utc = _datetime.datetime.utcfromtimestamp(_ts_sec)
            _hour = _dt_utc.hour + _dt_utc.minute / 60.0
            _dow  = float(_dt_utc.weekday())  # 0=Mon … 6=Sun
            out["hour_utc_sin"] = _math.sin(2.0 * _math.pi * _hour / 24.0)
            out["hour_utc_cos"] = _math.cos(2.0 * _math.pi * _hour / 24.0)
            out["dow_sin"]      = _math.sin(2.0 * _math.pi * _dow  / 7.0)
            out["dow_cos"]      = _math.cos(2.0 * _math.pi * _dow  / 7.0)
        except (ValueError, IndexError, OSError):
            out["hour_utc_sin"] = 0.0
            out["hour_utc_cos"] = 1.0
            out["dow_sin"]      = 0.0
            out["dow_cos"]      = 1.0
    else:
        out["hour_utc_sin"] = 0.0
        out["hour_utc_cos"] = 1.0
        out["dow_sin"]      = 0.0
        out["dow_cos"]      = 1.0

    # Replace inf/NaN
    out = out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def build_feature_matrix(
    df: pd.DataFrame,
    feature_columns: List[str] | None = None,
    label_column: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Convert DataFrame into (X, y) numpy arrays.
    """
    if feature_columns is None:
        # default to all numeric columns except label and timestamp-like ones
        exclude = {"timestamp"}
        if label_column:
            exclude.add(label_column)
        feature_columns = [
            c
            for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude
        ]

    X = df[feature_columns].to_numpy(dtype=np.float32)

    y = None
    if label_column is not None and label_column in df.columns:
        y = df[label_column].to_numpy(dtype=np.float32)

    return X, y
