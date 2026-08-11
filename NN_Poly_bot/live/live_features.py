from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Tuple, List

import joblib
import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import Config
from NN_Poly_bot.features.feature_engineering import (
    add_basic_features, build_feature_matrix, add_time_grid_features,
)
from NN_Poly_bot.live.polymarket_client import PolymarketClient, OrderBook, MarketInfo

# Try to import WS client for real-time ticks (optional, falls back to REST)
try:
    from NN_Poly_bot.live.polymarket_ws import PolymarketWSClient
    _WS_AVAILABLE = True
except ImportError:
    _WS_AVAILABLE = False
    PolymarketWSClient = None

_CLIENT: Optional[PolymarketClient] = None
_WS_CLIENT: Optional[PolymarketWSClient] = None
_WS_ENABLED: bool = False
_TOKEN_ID: Optional[str] = None
_MARKET: Optional[MarketInfo] = None
_TOKEN_DISCOVERED_AT: float = 0.0
_HIST_DF: Optional[pd.DataFrame] = None
_FEATURE_COLUMNS: Optional[List[str]] = None
_CURRENT_MARKET_SLUG: Optional[str] = None
_CONSECUTIVE_FETCH_ERRORS: int = 0
_MAX_FETCH_ERRORS_BEFORE_REDISCOVERY: int = 5  # tolerate transient timeouts
_CONSECUTIVE_WS_ERRORS: int = 0
_MAX_WS_ERRORS: int = 3

# â”€â”€ Time-grid live state (poly + OB + BTC ticks) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# These buffers accumulate per-market data for the time-grid feature builder.
# All reset when the market slug changes.
_BINANCE_CLIENT: Optional["BinanceClient"] = None  # noqa: F821
_BINANCE_TICK_BUFFER: list[dict] = []   # {t: ms_from_start, price, volume, is_sell}
_POLY_TICK_BUFFER: list[dict] = []      # {t: ms_from_start, p_yes, trigger_side, is_synthetic}
_POLY_OB_BUFFER: list[dict] = []        # {t: ms_from_start, p_yes, best_bid_price, ...}
_LAST_BINANCE_TIME_MS: int = 0          # last Binance trade time fetched (Unix ms)
_LAST_BINANCE_TRADE_ID: Optional[int] = None
_SCALER_CACHE = None                    # cached StandardScaler for time-grid path

# â”€â”€ Per-market full grid cache (for step-level access in paper trader) â”€â”€â”€â”€â”€â”€â”€â”€
# Maps slug â†’ full X_scaled array of shape [n_steps, n_feat]
# Enables paper trader to retrieve the feature window ending at any specific step,
# mirroring the backtester's valid_ends loop.
_FULL_GRID_CACHE: dict[str, np.ndarray | None] = {}
_GRID_CURRENT_STEP: dict[str, int] = {}  # slug -> current step index in grid
_VWAP_CACHE: dict[str, np.ndarray] = {}  # slug -> raw poly_vwap [n_steps] for btc_return_30

# -- Price-to-Beat (Chainlink oracle) cache ----------------------------------
_PRICE_TO_BEAT_CACHE: dict[str, float | None] = {}
_PTB_SOURCE: dict[str, str] = {}  # "scraped", "binance_fallback", "pending", "failed"
_PTB_SCRAPE_COMPLETE = threading.Event()  # signals when scrape is done for current market
_PTB_CONSECUTIVE_FALLBACKS: int = 0      # track consecutive fallback count


def _ensure_client_and_token(config: Config) -> Tuple[PolymarketClient, MarketInfo]:
    """
    Create a PolymarketClient and discover an active btc-updown-5m YES token_id.
    Optionally initialize WebSocket client for real-time ticks.
    """
    global _CLIENT, _WS_CLIENT, _WS_ENABLED, _TOKEN_ID, _MARKET, _TOKEN_DISCOVERED_AT

    live_cfg = config.raw.get("live", {})
    if _CLIENT is None:
        _CLIENT = PolymarketClient(
            base_url=live_cfg.get("polymarket_base_url", "https://clob.polymarket.com"),
            gamma_base_url=live_cfg.get("gamma_base_url", "https://gamma-api.polymarket.com"),
            timeout=3.0,
        )

    # Initialize WS client if enabled and available
    if _WS_AVAILABLE and not _WS_ENABLED and bool(live_cfg.get("use_websocket", False)):
        try:
            _WS_CLIENT = PolymarketWSClient(
                ws_url=live_cfg.get("polymarket_ws_url", "wss://ws-subscriptions-clob.polymarket.com/ws/market"),
                rest_base_url=live_cfg.get("polymarket_base_url", "https://clob.polymarket.com"),
                gamma_base_url=live_cfg.get("gamma_base_url", "https://gamma-api.polymarket.com"),
                timeout=float(live_cfg.get("fetch_timeout_seconds", 8.0)),
            )
            _WS_CLIENT.start()
            _WS_ENABLED = True
            print("[live_features] WebSocket enabled for real-time ticks (REST fallback available)")
        except Exception as e:
            print(f"[live_features] WS init failed, using REST polling: {e}")
            _WS_ENABLED = False

    # Refresh market periodically
    now = time.time()
    refresh_after_s = float(live_cfg.get("market_refresh_seconds", 30))
    market_expired = (
        _MARKET is not None
        and _MARKET.end_ts is not None
        and now > (_MARKET.end_ts + 5.0)
    )
    has_known_end = _MARKET is not None and _MARKET.end_ts is not None
    needs_timer_refresh = (
        not has_known_end and (now - _TOKEN_DISCOVERED_AT) > refresh_after_s
    )
    if (
        _TOKEN_ID is None
        or _MARKET is None
        or market_expired
        or needs_timer_refresh
    ):
        md = live_cfg.get("market_discovery", {}) or {}
        slug_prefix = md.get("slug_contains", "btc-updown-5m")
        interval_seconds = 300
        lookahead_slots = int(md.get("lookahead_slots", 3))
        _MARKET = _CLIENT.discover_btc_5m_market_info(
            slug_prefix=slug_prefix,
            interval_seconds=interval_seconds,
            lookahead_slots=lookahead_slots,
        )
        _TOKEN_ID = _MARKET.token_id_yes
        _TOKEN_DISCOVERED_AT = now

        # Subscribe to new market on WS if enabled
        if _WS_ENABLED and _WS_CLIENT is not None:
            _WS_CLIENT.subscribe_market(_MARKET.token_id_yes, _MARKET.token_id_no)

    return _CLIENT, _MARKET


def _ensure_feature_columns(config: Config) -> List[str]:
    """
    Load the same feature column order used during training.
    """
    global _FEATURE_COLUMNS
    if _FEATURE_COLUMNS is not None:
        return _FEATURE_COLUMNS

    cols_path = config.artifacts_root / "feature_columns.json"
    if cols_path.exists():
        try:
            series = pd.read_json(cols_path, typ="series")
            _FEATURE_COLUMNS = list(series.tolist())
        except Exception:
            _FEATURE_COLUMNS = None

    if _FEATURE_COLUMNS is None:
        raise FileNotFoundError(
            f"Missing feature_columns.json at {cols_path}. "
            "Run NN_Poly_bot.training.train first."
        )
    return _FEATURE_COLUMNS


def _update_history(
    market_start_ts: float,
    best_bid_yes: float,
    best_ask_yes: float,
    bid_size_yes: float,
    ask_size_yes: float,
    best_bid_no: float,
    best_ask_no: float,
    bid_size_no: float,
    ask_size_no: float,
    total_bid_depth: float = 0.0,
    total_ask_depth: float = 0.0,
    bid_depth_3: float = 0.0,
    ask_depth_3: float = 0.0,
    market_slug: Optional[str] = None,
    event_ts: Optional[float] = None,
) -> pd.DataFrame:
    """
    Maintain a rolling window of recent L1 snapshots and compute engineered features.

    When ``market_slug`` changes, the history buffer is reset to prevent
    new-market ticks (YES~0.50) from mixing with old-market ticks (YES~0.95),
    which corrupts rolling features like return_1, vol_10, etc.
    """
    global _HIST_DF, _CURRENT_MARKET_SLUG

    # Reset history when the market changes
    if market_slug is not None and market_slug != _CURRENT_MARKET_SLUG:
        if _CURRENT_MARKET_SLUG is not None:
            print(f"[live_features] Market changed: {_CURRENT_MARKET_SLUG} -> {market_slug}. Resetting history.")
        _HIST_DF = None
        # Also reset time-grid buffers (prevents cross-market contamination)
        # Pass old slug to clear its grid cache
        _reset_time_grid_buffers(slug=_CURRENT_MARKET_SLUG)
        _CURRENT_MARKET_SLUG = market_slug

    ts = float(event_ts) if event_ts is not None else time.time()
    rel_ms = int((ts - market_start_ts) * 1000)

    mid_yes = (float(best_bid_yes) + float(best_ask_yes)) / 2.0
    mid_no  = (float(best_bid_no)  + float(best_ask_no))  / 2.0
    row = {
        "timestamp": pd.to_datetime(ts, unit="s"),
        "market_slug": market_slug or "",
        "t": float(rel_ms),
        "t_x": float(rel_ms),
        "t_y": float(rel_ms),
        "p_yes": float(mid_yes),
        "p_no":  float(mid_no),
        "implied_prob": float(mid_yes),
        "price": float(mid_yes),
        "best_bid_price": float(best_bid_yes),
        "best_ask_price": float(best_ask_yes),
        "bid_size_1":     float(bid_size_yes),
        "ask_size_1":     float(ask_size_yes),
        "total_bid_depth": float(total_bid_depth),
        "total_ask_depth": float(total_ask_depth),
        "bid_depth_3":     float(bid_depth_3),
        "ask_depth_3":     float(ask_depth_3),
        "best_bid_price_no": float(best_bid_no),
        "best_ask_price_no": float(best_ask_no),
        "bid_size_1_no":     float(bid_size_no),
        "ask_size_1_no":     float(ask_size_no),
    }
    if _HIST_DF is None:
        _HIST_DF = pd.DataFrame([row])
    else:
        _HIST_DF = pd.concat([_HIST_DF, pd.DataFrame([row])], ignore_index=True)
        _HIST_DF = _HIST_DF.iloc[-1000:].reset_index(drop=True)

    engineered = add_basic_features(_HIST_DF)
    return engineered.iloc[[-1]]


def _build_ws_ob_dict(tick) -> dict:
    yes_bids = tick.yes_bids or []
    yes_asks = tick.yes_asks or []
    yes_price = float(tick.yes_price)
    return {
        "best_bid_price":  float(yes_bids[0][0]) if yes_bids else yes_price,
        "best_ask_price":  float(yes_asks[0][0]) if yes_asks else yes_price,
        "bid_size_1":      float(yes_bids[0][1]) if yes_bids else 0.0,
        "ask_size_1":      float(yes_asks[0][1]) if yes_asks else 0.0,
        "total_bid_depth": sum(float(level[1]) for level in yes_bids),
        "total_ask_depth": sum(float(level[1]) for level in yes_asks),
        "bid_depth_3":     sum(float(level[1]) for level in yes_bids[:3]),
    }


def _relative_market_ms(event_ts: float, market_start_ts: float, market_duration_s: float) -> float:
    market_duration_ms = max(int(market_duration_s * 1000), 1)
    rel_ms = int((float(event_ts) - market_start_ts) * 1000)
    rel_ms = max(0, min(rel_ms, market_duration_ms - 1))
    return float(rel_ms)


def get_live_features_raw(config: Config):
    """
    Fetch real-time market data from WebSocket (if enabled) or REST fallback.

    Tries WS first for actual trade prices + live OB snapshots. Falls back to
    REST polling if WS is disabled, unavailable, or returns no new ticks.
    This ensures zero downtime: even if WS fails, we continue with REST.

    Returns (X_raw, current_price, meta) or (None, None, None) on failure.
    """
    global _CONSECUTIVE_WS_ERRORS, _WS_ENABLED, _TOKEN_ID, _MARKET, _CONSECUTIVE_FETCH_ERRORS

    # ---- Try WebSocket first (if enabled) ----
    if _WS_ENABLED and _WS_CLIENT is not None:
        try:
            live_cfg = config.raw.get("live", {})
            max_ws_ticks = max(1, int(live_cfg.get("ws_max_ticks_per_poll", 1000)))
            ticks = _WS_CLIENT.drain_ticks(max_items=max_ws_ticks)
            if ticks:
                client, market = _ensure_client_and_token(config)
                now = time.time()
                market_duration_s = float(live_cfg.get("market_duration_seconds", 300.0))

                # Market time checks
                if market.end_ts is not None and now < (market.end_ts - market_duration_s):
                    return None, None, None
                if market.end_ts is not None and now >= market.end_ts:
                    return None, None, None

                max_pair_dev = float(live_cfg.get("yes_no_sum_max_deviation", 0.10))
                market_start_ts = (market.end_ts - market_duration_s) if market.end_ts is not None else time.time()
                row = None
                latest_tick = None
                for tick in ticks:
                    yes_price = float(tick.yes_price)
                    no_price = float(tick.no_price)
                    if abs(yes_price + no_price - 1.0) > max_pair_dev:
                        continue

                    row = _update_history(
                        market_start_ts=market_start_ts,
                        best_bid_yes=float(tick.yes_bids[0][0]) if tick.yes_bids else yes_price,
                        best_ask_yes=float(tick.yes_asks[0][0]) if tick.yes_asks else yes_price,
                        bid_size_yes=float(tick.yes_bids[0][1]) if tick.yes_bids else 0.0,
                        ask_size_yes=float(tick.yes_asks[0][1]) if tick.yes_asks else 0.0,
                        best_bid_no=float(tick.no_bids[0][0]) if tick.no_bids else no_price,
                        best_ask_no=float(tick.no_asks[0][0]) if tick.no_asks else no_price,
                        bid_size_no=float(tick.no_bids[0][1]) if tick.no_bids else 0.0,
                        ask_size_no=float(tick.no_asks[0][1]) if tick.no_asks else 0.0,
                        total_bid_depth=sum(float(level[1]) for level in tick.yes_bids),
                        total_ask_depth=sum(float(level[1]) for level in tick.yes_asks),
                        bid_depth_3=sum(float(level[1]) for level in tick.yes_bids[:3]),
                        ask_depth_3=sum(float(level[1]) for level in tick.yes_asks[:3]),
                        market_slug=market.slug,
                        event_ts=tick.timestamp,
                    )
                    latest_tick = tick

                if latest_tick is not None and row is not None:
                    yes_price = float(latest_tick.yes_price)
                    no_price = float(latest_tick.no_price)
                    _CONSECUTIVE_WS_ERRORS = 0

                    feature_columns = _ensure_feature_columns(config)
                    for c in feature_columns:
                        if c not in row.columns:
                            row[c] = 0.0
                    X_raw, _ = build_feature_matrix(row, feature_columns=feature_columns, label_column=None)

                    current_price = yes_price
                    meta = {
                        "token_id":    market.token_id_yes,
                        "token_id_no": market.token_id_no,
                        "slug":        market.slug,
                        "end_ts":      market.end_ts,
                        "yes_price":   yes_price,
                        "no_price":    no_price,
                    }
                    return X_raw, current_price, meta
        except Exception as e:
            _CONSECUTIVE_WS_ERRORS += 1
            if _CONSECUTIVE_WS_ERRORS >= _MAX_WS_ERRORS:
                print(f"[live_features] WS disabled after {_MAX_WS_ERRORS} errors, using REST only")
                _WS_ENABLED = False

    # ---- Fallback to REST polling ----
    try:
        client, market = _ensure_client_and_token(config)
        now = time.time()
        live_cfg = config.raw.get("live", {})
        market_duration_s = float(live_cfg.get("market_duration_seconds", 300.0))

        if market.end_ts is not None and now < (market.end_ts - market_duration_s):
            return None, None, None

        if market.end_ts is not None and now >= market.end_ts:
            return None, None, None

        ob_yes: OrderBook = client.get_orderbook(market.token_id_yes)
        ob_no:  OrderBook = client.get_orderbook(market.token_id_no)

    except Exception as exc:
        _CONSECUTIVE_FETCH_ERRORS += 1
        if _CONSECUTIVE_FETCH_ERRORS >= _MAX_FETCH_ERRORS_BEFORE_REDISCOVERY:
            _TOKEN_ID = None
            _MARKET = None
            _CONSECUTIVE_FETCH_ERRORS = 0
            print(f"[live_features] {_MAX_FETCH_ERRORS_BEFORE_REDISCOVERY} consecutive fetch errors -- "
                  f"forcing rediscovery. Last: {exc}")
        return None, None, None

    _CONSECUTIVE_FETCH_ERRORS = 0

    best_bid_yes = ob_yes.best_bid
    best_ask_yes = ob_yes.best_ask
    best_bid_no  = ob_no.best_bid
    best_ask_no  = ob_no.best_ask
    if best_bid_yes is None or best_ask_yes is None or best_bid_no is None or best_ask_no is None:
        return None, None, None

    max_pair_dev = float(live_cfg.get("yes_no_sum_max_deviation", 0.10))
    raw_mid_yes = (float(best_bid_yes) + float(best_ask_yes)) / 2.0
    raw_mid_no  = (float(best_bid_no)  + float(best_ask_no))  / 2.0
    if abs(raw_mid_yes + raw_mid_no - 1.0) > max_pair_dev:
        return None, None, None

    bid_size_yes = float(ob_yes.bids[0][1]) if ob_yes.bids else 0.0
    ask_size_yes = float(ob_yes.asks[0][1]) if ob_yes.asks else 0.0
    bid_size_no  = float(ob_no.bids[0][1])  if ob_no.bids  else 0.0
    ask_size_no  = float(ob_no.asks[0][1])  if ob_no.asks  else 0.0

    total_bid_depth = sum(float(l[1]) for l in ob_yes.bids)
    total_ask_depth = sum(float(l[1]) for l in ob_yes.asks)
    bid_depth_3     = sum(float(l[1]) for l in ob_yes.bids[:3])
    ask_depth_3     = sum(float(l[1]) for l in ob_yes.asks[:3])

    market_start_ts = (market.end_ts - market_duration_s) if market.end_ts is not None else time.time()
    row = _update_history(
        market_start_ts=market_start_ts,
        best_bid_yes=best_bid_yes,
        best_ask_yes=best_ask_yes,
        bid_size_yes=bid_size_yes,
        ask_size_yes=ask_size_yes,
        best_bid_no=best_bid_no,
        best_ask_no=best_ask_no,
        bid_size_no=bid_size_no,
        ask_size_no=ask_size_no,
        total_bid_depth=total_bid_depth,
        total_ask_depth=total_ask_depth,
        bid_depth_3=bid_depth_3,
        ask_depth_3=ask_depth_3,
        market_slug=market.slug,
    )

    feature_columns = _ensure_feature_columns(config)
    for c in feature_columns:
        if c not in row.columns:
            row[c] = 0.0
    X_raw, _ = build_feature_matrix(row, feature_columns=feature_columns, label_column=None)

    yes_price = float(row["p_yes"].iloc[0]) if "p_yes" in row.columns else float(row["price"].iloc[0])
    no_price  = float(row["p_no"].iloc[0])  if "p_no"  in row.columns else float(1.0 - yes_price)
    if abs(yes_price + no_price - 1.0) > 0.15:
        no_price = max(0.0, min(1.0, 1.0 - yes_price))

    current_price = float(row["price"].iloc[0])
    meta = {
        "token_id":    market.token_id_yes,
        "token_id_no": market.token_id_no,
        "slug":        market.slug,
        "end_ts":      market.end_ts,
        "yes_price":   yes_price,
        "no_price":    no_price,
    }
    return X_raw, current_price, meta


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Time-grid live feature builder
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _reset_time_grid_buffers(slug: Optional[str] = None) -> None:
    """Reset all per-market time-grid state. Called on market slug change.

    If slug is provided, also clears the full grid cache for that market.
    """
    global _BINANCE_TICK_BUFFER, _POLY_TICK_BUFFER, _POLY_OB_BUFFER, _LAST_BINANCE_TIME_MS, _LAST_BINANCE_TRADE_ID
    global _FULL_GRID_CACHE, _GRID_CURRENT_STEP, _VWAP_CACHE
    _BINANCE_TICK_BUFFER = []
    _POLY_TICK_BUFFER = []
    _POLY_OB_BUFFER = []
    _LAST_BINANCE_TIME_MS = 0
    _LAST_BINANCE_TRADE_ID = None
    if slug is not None:
        _FULL_GRID_CACHE.pop(slug, None)
        _GRID_CURRENT_STEP.pop(slug, None)
        _VWAP_CACHE.pop(slug, None)


def _scrape_ptb_background(slug: str) -> None:
    """Background thread: scrape Price-to-Beat for slug via Playwright fetch."""
    global _PTB_CONSECUTIVE_FALLBACKS
    try:
        # Try to import and use the batch scraper's fetch function
        import sys
        scraper_path = str(Path(__file__).resolve().parents[1] / "data")
        if scraper_path not in sys.path:
            sys.path.insert(0, scraper_path)
        try:
            from scrape_historical_ptb import fetch_price_to_beat_sync
            price = fetch_price_to_beat_sync(slug)
        except (ImportError, Exception):
            price = None

        if price and price > 0:
            _PRICE_TO_BEAT_CACHE[slug] = price
            _PTB_SOURCE[slug] = "scraped"
            _PTB_CONSECUTIVE_FALLBACKS = 0
            print(f"  [PTB] Got Price to Beat for {slug}: ${price:,.2f}")
        else:
            _PRICE_TO_BEAT_CACHE[slug] = None
            _PTB_SOURCE[slug] = "failed"
            _PTB_CONSECUTIVE_FALLBACKS += 1
            print(f"  [PTB] FAILED for {slug}, will use Binance fallback (consecutive: {_PTB_CONSECUTIVE_FALLBACKS})")
            if _PTB_CONSECUTIVE_FALLBACKS >= 3:
                print(f"  [PTB] WARNING: {_PTB_CONSECUTIVE_FALLBACKS} consecutive fallbacks -- Playwright may be broken")
    except Exception as e:
        _PRICE_TO_BEAT_CACHE[slug] = None
        _PTB_SOURCE[slug] = "failed"
        _PTB_CONSECUTIVE_FALLBACKS += 1
        print(f"  [PTB] Scrape error for {slug}: {e}")
    finally:
        _PTB_SCRAPE_COMPLETE.set()


def start_ptb_scrape(slug: str, config: Config) -> None:
    """Kick off background PTB scrape for slug (call on market switch)."""
    live_cfg = config.raw.get("live", {})
    if not live_cfg.get("scrape_price_to_beat", True):
        _PRICE_TO_BEAT_CACHE[slug] = None
        _PTB_SOURCE[slug] = "disabled"
        _PTB_SCRAPE_COMPLETE.set()
        return
    _PTB_SCRAPE_COMPLETE.clear()
    _PTB_SOURCE[slug] = "pending"
    t = threading.Thread(target=_scrape_ptb_background, args=(slug,), daemon=True)
    t.start()


def wait_for_ptb(slug: str, config: Config) -> float | None:
    """Block until PTB is available (or timeout). Returns price or None."""
    live_cfg = config.raw.get("live", {})
    timeout = float(live_cfg.get("ptb_scrape_timeout_seconds", 12.0))
    if not _PTB_SCRAPE_COMPLETE.is_set():
        _PTB_SCRAPE_COMPLETE.wait(timeout=timeout)
    return _PRICE_TO_BEAT_CACHE.get(slug)


def get_cached_ptb(slug: str) -> float | None:
    """Return cached PTB for slug (non-blocking)."""
    return _PRICE_TO_BEAT_CACHE.get(slug)


def _ensure_binance_client(config: Config) -> "BinanceClient":  # noqa: F821
    global _BINANCE_CLIENT
    if _BINANCE_CLIENT is None:
        from NN_Poly_bot.live.binance_client import BinanceClient
        live_cfg = config.raw.get("live", {})
        symbol = live_cfg.get("binance_symbol", "BTCUSDT")
        timeout = float(live_cfg.get("binance_timeout_seconds", 5.0))
        _BINANCE_CLIENT = BinanceClient(symbol=symbol, timeout=timeout)
    return _BINANCE_CLIENT


def _ensure_scaler(config: Config):
    global _SCALER_CACHE
    if _SCALER_CACHE is not None:
        return _SCALER_CACHE
    scaler_path = config.artifacts_root / "feature_scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Missing scaler: {scaler_path}")
    _SCALER_CACHE = joblib.load(scaler_path)
    return _SCALER_CACHE


def _update_binance_buffer(config: Config, market_start_ts_ms: int) -> None:
    """
    Fetch new Binance trades since last fetch and append to _BINANCE_TICK_BUFFER.
    Converts Unix ms timestamps to t = ms_from_market_start.
    """
    global _BINANCE_TICK_BUFFER, _LAST_BINANCE_TIME_MS, _LAST_BINANCE_TRADE_ID

    since_ms = max(market_start_ts_ms, _LAST_BINANCE_TIME_MS)
    if since_ms >= int(time.time() * 1000):
        return

    try:
        client = _ensure_binance_client(config)
        max_batches = int(config.raw.get("live", {}).get("binance_max_batches_per_poll", 20))
        new_trades = client.get_trades_since(
            since_ms=since_ms,
            last_trade_id=_LAST_BINANCE_TRADE_ID,
            max_batches=max_batches,
        )
    except Exception as e:
        print(f"[live_features] Binance fetch error: {e}")
        return

    if not new_trades:
        return

    seen_ids = {t["id"] for t in _BINANCE_TICK_BUFFER if "id" in t}
    added = 0
    last_time = _LAST_BINANCE_TIME_MS
    last_trade_id = _LAST_BINANCE_TRADE_ID
    for trade in new_trades:
        if trade["id"] in seen_ids:
            continue
        t_ms = trade["time"] - market_start_ts_ms
        if t_ms < 0:
            continue
        _BINANCE_TICK_BUFFER.append({
            "id":      trade["id"],
            "t":       float(t_ms),
            "price":   trade["price"],
            "volume":  trade["volume"],
            "is_sell": trade["is_sell"],
        })
        seen_ids.add(trade["id"])
        added += 1
        if trade["time"] > last_time:
            last_time = trade["time"]
        if last_trade_id is None or trade["id"] > last_trade_id:
            last_trade_id = trade["id"]

    _LAST_BINANCE_TIME_MS = last_time
    _LAST_BINANCE_TRADE_ID = last_trade_id


def get_live_time_grid_features(
    config: Config,
    seq_len: int,
    scaler,
) -> tuple[np.ndarray | None, float | None, dict | None]:
    """
    Time-grid live feature builder.

    Fetches current Polymarket OB (REST or WS), accumulates into per-market
    poly + OB + Binance buffers, builds the 60-step time-grid, applies
    add_time_grid_features(), scales with the provided scaler, and returns
    the last seq_len rows as a numpy array [seq_len, n_features].

    Returns (grid_array, current_price, meta) or (None, None, None) on failure.
    """
    global _BINANCE_TICK_BUFFER, _POLY_OB_BUFFER, _POLY_TICK_BUFFER, _LAST_BINANCE_TIME_MS
    global _CONSECUTIVE_FETCH_ERRORS, _CONSECUTIVE_WS_ERRORS, _WS_ENABLED
    global _TOKEN_ID, _MARKET

    from NN_Poly_bot.data.preprocess import (
        resample_poly_ticks_to_grid,
        resample_ob_to_grid,
        resample_binance_to_grid,
    )

    # â”€â”€ Step 1: Discover market and fetch OB â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Try WS first, fall back to REST
    yes_price = no_price = None
    ob_dict: dict | None = None
    market = None
    has_trade_tick = False
    ws_poly_records: list[dict] = []
    ws_ob_records: list[dict] = []
    live_cfg = config.raw.get("live", {})
    market_duration_s = float(live_cfg.get("market_duration_seconds", 300.0))

    if _WS_ENABLED and _WS_CLIENT is not None:
        try:
            max_ws_ticks = max(1, int(live_cfg.get("ws_max_ticks_per_poll", 1000)))
            ticks = _WS_CLIENT.drain_ticks(max_items=max_ws_ticks)
            if ticks:
                client, market = _ensure_client_and_token(config)
                now = time.time()
                if market.end_ts is not None and (now >= market.end_ts or now < market.end_ts - market_duration_s):
                    return None, None, None

                max_pair_dev = float(live_cfg.get("yes_no_sum_max_deviation", 0.10))
                market_start_ts = (market.end_ts - market_duration_s) if market.end_ts is not None else time.time()
                for tick in ticks:
                    yp = float(tick.yes_price)
                    np_ = float(tick.no_price)
                    if abs(yp + np_ - 1.0) > max_pair_dev:
                        continue

                    tick_ob = _build_ws_ob_dict(tick)
                    tick_t_ms = _relative_market_ms(
                        event_ts=tick.timestamp,
                        market_start_ts=market_start_ts,
                        market_duration_s=market_duration_s,
                    )
                    mid = (tick_ob["best_bid_price"] + tick_ob["best_ask_price"]) / 2.0
                    ws_poly_records.append({
                        "t": tick_t_ms,
                        "p_yes": yp,
                        "trigger_side": "YES" if yp >= mid else "NO",
                        "is_synthetic": False,
                    })
                    ws_ob_records.append({
                        "t": tick_t_ms,
                        "best_bid_price": tick_ob["best_bid_price"],
                        "best_ask_price": tick_ob["best_ask_price"],
                        "bid_size_1": tick_ob["bid_size_1"],
                        "ask_size_1": tick_ob["ask_size_1"],
                        "total_bid_depth": tick_ob["total_bid_depth"],
                        "total_ask_depth": tick_ob["total_ask_depth"],
                        "bid_depth_3": tick_ob["bid_depth_3"],
                    })
                    yes_price = yp
                    no_price = np_
                    ob_dict = tick_ob

                if ws_poly_records:
                    has_trade_tick = True
                    _CONSECUTIVE_WS_ERRORS = 0
        except Exception:
            _CONSECUTIVE_WS_ERRORS += 1
            if _CONSECUTIVE_WS_ERRORS >= _MAX_WS_ERRORS:
                print(f"[live_features] WS disabled after {_MAX_WS_ERRORS} errors (time-grid)")
                _WS_ENABLED = False

    if yes_price is None:
        # REST fallback
        try:
            client, market = _ensure_client_and_token(config)
            now = time.time()
            live_cfg = config.raw.get("live", {})
            market_duration_s = float(live_cfg.get("market_duration_seconds", 300.0))
            if market.end_ts is not None and (now >= market.end_ts or now < market.end_ts - market_duration_s):
                return None, None, None

            ob_yes_r: OrderBook = client.get_orderbook(market.token_id_yes)
            ob_no_r:  OrderBook = client.get_orderbook(market.token_id_no)
        except Exception as exc:
            _CONSECUTIVE_FETCH_ERRORS += 1
            if _CONSECUTIVE_FETCH_ERRORS >= _MAX_FETCH_ERRORS_BEFORE_REDISCOVERY:
                _TOKEN_ID = None; _MARKET = None; _CONSECUTIVE_FETCH_ERRORS = 0
                print(f"[live_features] forcing rediscovery: {exc}")
            return None, None, None

        _CONSECUTIVE_FETCH_ERRORS = 0

        if ob_yes_r.best_bid is None or ob_yes_r.best_ask is None:
            return None, None, None

        live_cfg = config.raw.get("live", {})
        max_pair_dev = float(live_cfg.get("yes_no_sum_max_deviation", 0.10))
        yes_price = (float(ob_yes_r.best_bid) + float(ob_yes_r.best_ask)) / 2.0
        no_price  = (float(ob_no_r.best_bid or 0) + float(ob_no_r.best_ask or 0)) / 2.0 if (ob_no_r.best_bid and ob_no_r.best_ask) else (1.0 - yes_price)
        if abs(yes_price + no_price - 1.0) > max_pair_dev:
            return None, None, None

        ob_dict = {
            "best_bid_price":  float(ob_yes_r.best_bid),
            "best_ask_price":  float(ob_yes_r.best_ask),
            "bid_size_1":      float(ob_yes_r.bids[0][1]) if ob_yes_r.bids else 0.0,
            "ask_size_1":      float(ob_yes_r.asks[0][1]) if ob_yes_r.asks else 0.0,
            "total_bid_depth": sum(float(l[1]) for l in ob_yes_r.bids),
            "total_ask_depth": sum(float(l[1]) for l in ob_yes_r.asks),
            "bid_depth_3":     sum(float(l[1]) for l in ob_yes_r.bids[:3]),
        }

    if market is None or ob_dict is None:
        return None, None, None

    # â”€â”€ Step 2: Market start time and slug change detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    market_start_ts = (market.end_ts - market_duration_s) if market.end_ts is not None else time.time()
    market_start_ts_ms = int(market_start_ts * 1000)
    now_ts = time.time()
    t_ms = int((now_ts - market_start_ts) * 1000)

    # Trigger slug-change reset (also resets _BINANCE_TICK_BUFFER via _reset_time_grid_buffers)
    _update_history(
        market_start_ts=market_start_ts,
        best_bid_yes=ob_dict["best_bid_price"],
        best_ask_yes=ob_dict["best_ask_price"],
        bid_size_yes=ob_dict["bid_size_1"],
        ask_size_yes=ob_dict["ask_size_1"],
        best_bid_no=1.0 - ob_dict["best_ask_price"],
        best_ask_no=1.0 - ob_dict["best_bid_price"],
        bid_size_no=0.0,
        ask_size_no=0.0,
        total_bid_depth=ob_dict["total_bid_depth"],
        total_ask_depth=ob_dict["total_ask_depth"],
        bid_depth_3=ob_dict["bid_depth_3"],
        market_slug=market.slug,
    )


    # â”€â”€ Step 3: Append current OB/poly tick to live buffers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if ws_ob_records:
        _POLY_OB_BUFFER.extend(ws_ob_records)
        _POLY_TICK_BUFFER.extend(ws_poly_records)
    else:
        _POLY_OB_BUFFER.append({
            "t":               float(t_ms),
            "p_yes":           yes_price,
            "best_bid_price":  ob_dict["best_bid_price"],
            "best_ask_price":  ob_dict["best_ask_price"],
            "bid_size_1":      ob_dict["bid_size_1"],
            "ask_size_1":      ob_dict["ask_size_1"],
            "total_bid_depth": ob_dict["total_bid_depth"],
            "total_ask_depth": ob_dict["total_ask_depth"],
            "bid_depth_3":     ob_dict["bid_depth_3"],
        })

    if not ws_poly_records and not has_trade_tick:
        # REST polling still needs a live Polymarket price path. Mark these
        # quote-derived observations as synthetic so trade-count features remain
        # tied to real prints while price-based features keep updating.
        _POLY_TICK_BUFFER.append({
            "t": float(t_ms),
            "p_yes": yes_price,
            "trigger_side": "",
            "is_synthetic": True,
        })

    # â”€â”€ Step 4: Update Binance tick buffer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    _update_binance_buffer(config, market_start_ts_ms)

    # Gracefully handle empty Binance tick buffer â€” zero-fill BTC features rather
    # than returning None (model was pre-trained on zero-filled BTC for many markets).
    if not _BINANCE_TICK_BUFFER:
        print("[live_features] WARNING: Binance tick buffer empty â€” BTC features will be zero")

    # â”€â”€ Step 5: Build 60-step time-grid from poly+OB+BTC-ticks buffers â”€â”€â”€â”€â”€â”€â”€
    grid_ms = int(config.raw.get("training", {}).get("time_grid_seconds", 5)) * 1000
    n_steps = 60

    poly_ticks = [
        {
            "t": r["t"],
            "p_yes": r["p_yes"],
            "trigger_side": r.get("trigger_side", ""),
            "is_synthetic": bool(r.get("is_synthetic", False)),
        }
        for r in _POLY_TICK_BUFFER
    ]
    ob_records = [
        {
            "t":               r["t"],
            "best_bid_price":  r["best_bid_price"],
            "best_ask_price":  r["best_ask_price"],
            "bid_size_1":      r["bid_size_1"],
            "ask_size_1":      r["ask_size_1"],
            "total_bid_depth": r["total_bid_depth"],
            "total_ask_depth": r["total_ask_depth"],
            "bid_depth_3":     r["bid_depth_3"],
        }
        for r in _POLY_OB_BUFFER
    ]

    poly_grid = resample_poly_ticks_to_grid(poly_ticks, grid_ms=grid_ms, n_steps=n_steps)
    ob_grid   = resample_ob_to_grid(ob_records, grid_ms=grid_ms, n_steps=n_steps)
    ptb = _PRICE_TO_BEAT_CACHE.get(_CURRENT_MARKET_SLUG) if _CURRENT_MARKET_SLUG else None
    btc_grid  = resample_binance_to_grid(list(_BINANCE_TICK_BUFFER), grid_ms=grid_ms, n_steps=n_steps,
                                          price_to_beat=ptb)

    grid = poly_grid.join(ob_grid, how="left").join(btc_grid, how="left")

    grid["time_elapsed_frac"]  = grid.index.astype(float) / n_steps
    grid["time_remaining_frac"] = 1.0 - grid["time_elapsed_frac"]
    grid["has_ptb"] = 1.0 if ptb is not None else 0.0
    grid = grid.reset_index()  # adds 'step' column
    grid = grid.fillna(0.0)

    grid = add_time_grid_features(grid, slug=_CURRENT_MARKET_SLUG)

    # â”€â”€ Step 6: Build scaled feature matrix â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    feature_columns = _ensure_feature_columns(config)
    # Select and order columns; fill missing with 0
    feat_cols_present = [c for c in feature_columns if c in grid.columns]
    X = grid[feat_cols_present].values.astype(np.float32)
    # Pad missing columns
    if len(feat_cols_present) < len(feature_columns):
        full = np.zeros((len(grid), len(feature_columns)), dtype=np.float32)
        for i, col in enumerate(feature_columns):
            if col in grid.columns:
                full[:, i] = grid[col].values.astype(np.float32)
        X = full

    if X.shape[0] < seq_len:
        return None, None, None

    # Scale using the provided scaler
    try:
        X_scaled = scaler.transform(X)
    except Exception:
        return None, None, None

    X_scaled = X_scaled.astype(np.float32)

    # â”€â”€ Cache full scaled grid for step-level access by paper trader â”€â”€â”€â”€â”€â”€
    # Compute the current grid step index (t_ms // grid_ms, capped at n_steps-1)
    _cur_step = min(int(t_ms // grid_ms), n_steps - 1)
    if market.slug:
        _FULL_GRID_CACHE[market.slug] = X_scaled          # shape [n_steps, n_feat]
        _GRID_CURRENT_STEP[market.slug] = _cur_step
        if "poly_vwap" in grid.columns:
            _VWAP_CACHE[market.slug] = grid["poly_vwap"].values.astype(np.float32)

    grid_array = X_scaled[-seq_len:]

    meta = {
        "token_id":    market.token_id_yes,
        "token_id_no": market.token_id_no,
        "slug":        market.slug,
        "end_ts":      market.end_ts,
        "yes_price":   yes_price,
        "no_price":    no_price,
        "current_step": _cur_step,
    }
    return grid_array, float(yes_price), meta


def get_latest_btc_price() -> Optional[float]:
    """Return most recent BTC price from the live Binance tick buffer, or None."""
    if _BINANCE_TICK_BUFFER:
        return _BINANCE_TICK_BUFFER[-1].get("price")
    return None


def fetch_resolved_winner(slug: str) -> Optional[float]:
    """Query the Gamma API for the authoritative resolution outcome of a market.

    Returns 1.0 if YES won, 0.0 if NO won, or None if the oracle has not
    yet resolved the market or the request fails.  Use this instead of the
    last-tick price heuristic whenever possible.
    """
    global _CLIENT
    if _CLIENT is None or not slug:
        return None
    return _CLIENT.fetch_market_winner(slug)


def get_live_time_grid_at_step(
    slug: str,
    step: int,
    seq_len: int,
) -> Optional[np.ndarray]:
    """
    Return the scaled feature window [seq_len, n_feat] ending at `step` for the given market.

    This mirrors the backtester's `X_scaled[step - seq_len + 1 : step + 1]` slice,
    allowing the paper trader to evaluate each valid_end step independently.

    Returns None if the cache doesn't have enough data for the requested step.
    """
    grid = _FULL_GRID_CACHE.get(slug)
    if grid is None:
        return None
    n_rows = grid.shape[0]
    start = step - seq_len + 1
    if start < 0 or step >= n_rows:
        return None
    return grid[start : step + 1]


def get_vwap_at_step(slug: str, step: int) -> Optional[float]:
    """Return the raw poly_vwap price at grid step `step` for the given market.

    Used to compute btc_return_30 = vwap[step] - vwap[max(0, step-30)] for the meta-learner.
    Returns None if the vwap cache is not populated for this slug.
    """
    vwap = _VWAP_CACHE.get(slug)
    if vwap is None or len(vwap) == 0:
        return None
    if step < 0 or step >= len(vwap):
        return None
    return float(vwap[step])


def get_binance_5m_features(
    step_idx: int,
    seq_len: int,
    scaler,  # sklearn StandardScaler fitted during Model A 5m training
) -> Optional[np.ndarray]:
    """Build a Binance 5m feature window ending at ``step_idx`` from the live tick buffer.

    Uses _BINANCE_TICK_BUFFER (accumulated by the Binance polling loop) to compute
    the same 300-step, 1s-bin feature grid used during Model A 5m training.

    The ticks in _BINANCE_TICK_BUFFER use the live format:
        {t: ms_from_market_start, price: float, volume: float, is_sell: bool}
    which matches the format expected by build_feature_grid_5m().

    Args:
        step_idx:  Current 5m-grid step (one step = 5s for the *Poly* 5m grid).
                   We map this to seconds elapsed: step_idx * 5 seconds.
        seq_len:   Window length for the Model A 5m network (typically 120 steps at 1s).
        scaler:    StandardScaler to apply to raw features.

    Returns:
        np.ndarray of shape [seq_len, 40] float32, or None if insufficient data.
    """
    try:
        from NN_Poly_bot.binance_5m.feature_eng_5m import build_feature_grid_5m, N_STEPS
        from NN_Poly_bot.binance_5m.data_loader_5m import GRID_MS
    except ImportError:
        return None

    ticks = list(_BINANCE_TICK_BUFFER)
    if len(ticks) < 10:
        return None

    # Build the full 300-step grid
    full_grid = build_feature_grid_5m(ticks, n_steps=N_STEPS, grid_ms=GRID_MS)  # [300, 40]

    # The current Poly step maps to Binance 1s step: Poly uses 5s bins, so
    # step_idx * 5 gives the elapsed seconds, which equals the 1s bin index.
    binance_step = step_idx * 5
    end = min(binance_step, N_STEPS - 1)
    start = end - seq_len + 1
    if start < 0:
        return None

    window = full_grid[start : end + 1]  # [seq_len, 40]
    if window.shape[0] < seq_len:
        return None

    if scaler is not None:
        flat = window.reshape(-1, window.shape[-1])
        flat = scaler.transform(flat).astype(np.float32)
        window = flat.reshape(seq_len, -1)

    return window.astype(np.float32)
