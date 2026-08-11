"""
hourly/paper_trader_1h.py — 1-hour BTC prediction paper trader.

Uses Model A (BTC direction predictor) as the sole signal.
No evolution. No Model B (deferred). Simple, clean trading loop.

Usage:
    python -m NN_Poly_bot.hourly.paper_trader_1h

How it works:
    1. Discover active "bitcoin-up-or-down-*" 1h market on Polymarket (Gamma API)
    2. Align to the hour boundary, start accumulating Binance trades via LiveGrid1h
    3. Every ~28s: rebuild feature grid, run Model A inference
    4. Trade window: step 48-66 (24-33 min into hour) — model has 70%+ accuracy
       and Polymarket hasn't yet priced in what the model sees
    5. Entry: strategy_engine filter + model confidence + edge vs market price
    6. Calibration: raw prob -> calibrated prob (model understimates confidence above 0.6)
    7. Settle from Binance open vs close at hour end (no waiting for Polymarket oracle)
    8. CSV log of every trade and equity curve
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

try:
    from zoneinfo import ZoneInfo
    _HAS_ZONEINFO = True
except ImportError:
    _HAS_ZONEINFO = False

import numpy as np
import requests
import torch

from NN_Poly_bot.config.env import load_config, Config
from NN_Poly_bot.hourly.inference_1h import load_model_a_bundle, infer_model_a
from NN_Poly_bot.hourly.feature_eng_1h import build_feature_grid, N_STEPS, N_FEATURES
from NN_Poly_bot.hourly.data_loader_1h import GRID_MS, MARKET_MS
from NN_Poly_bot.core.strategy_engine import StrategyParams, decide_trade_action
from NN_Poly_bot.core.risk_engine import (
    compute_dd_kelly, compute_effective_probability,
    compute_bet_size, scale_kelly_by_conviction,
)
from NN_Poly_bot.live.binance_client import BinanceClient
from NN_Poly_bot.live.state_writer import DashboardStateWriter


# ── Constants ──────────────────────────────────────────────────────────────────
SEQ_LEN       = 48    # 48 × 10s = 8 minutes of context (focused on recent microstructure)
MAX_EVAL_STEP = 198   # stop new trades at step 198 = 33 min (33*60/10 = 198)
TAKER_FEE     = 0.02

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL  = "https://clob.polymarket.com"

# ANSI colours
_G   = "\033[92m"   # bright green
_R   = "\033[91m"   # bright red
_Y   = "\033[93m"   # bright yellow
_C   = "\033[96m"   # bright cyan
_W   = "\033[1m"    # bold
_DIM = "\033[2m"    # dim
_X   = "\033[0m"    # reset

def _col(s: str, c: str) -> str:
    return f"{c}{s}{_X}"


# ── LiveGrid1h ─────────────────────────────────────────────────────────────────

class LiveGrid1h:
    """Accumulates Binance trades from the start of the current hour and
    builds the [120, 40] feature grid on demand.

    Uses BinanceClient.get_trades_since() for pagination-safe polling with
    ID-based deduplication so trades are never double-counted across polls.
    """

    def __init__(self, binance_client: BinanceClient, hour_start_ms: int):
        self._client         = binance_client
        self.hour_start_ms   = hour_start_ms
        self._ticks: list[dict] = []
        self._seen_ids: set[int] = set()
        self._last_trade_id: Optional[int] = None

    def poll(self) -> int:
        """Fetch new trades since last poll. Returns current step (0-119)."""
        # First poll on a late join may need many batches to catch up.
        # BTC/USDT does ~300 aggTrades/min; 33 min in = ~10k trades = 10+ batches.
        is_first = self._last_trade_id is None
        batches  = 30 if is_first else 5

        # Retry up to 3 times on first poll to survive transient Binance failures.
        max_attempts = 3 if is_first else 1
        trades: list[dict] = []
        for attempt in range(max_attempts):
            trades = self._client.get_trades_since(
                since_ms=self.hour_start_ms,
                last_trade_id=self._last_trade_id,
                max_batches=batches,
            )
            if trades:
                break
            if is_first and attempt < max_attempts - 1:
                print(f"  [LiveGrid1h] Binance returned 0 trades (attempt {attempt+1}/{max_attempts}), retrying in 5s...")
                time.sleep(5)

        if is_first and not trades:
            print(f"  [LiveGrid1h] WARNING: Binance returned 0 trades after {max_attempts} attempts "
                  f"(startTime={self.hour_start_ms}). Check network / Binance API access.")

        new_count = 0
        for trade in trades:
            tid = trade["id"]
            if tid in self._seen_ids:
                continue
            rel_ms = trade["time"] - self.hour_start_ms
            if 0 <= rel_ms < MARKET_MS:
                self._ticks.append({
                    "t":       int(rel_ms),
                    "price":   trade["price"],
                    "volume":  trade["volume"],
                    "is_sell": trade["is_sell"],
                })
                self._seen_ids.add(tid)
                new_count += 1
        if trades:
            self._last_trade_id = max(t["id"] for t in trades)
        if is_first and new_count > 0:
            print(f"  [LiveGrid1h] Initial catch-up: {new_count} ticks loaded")

        elapsed_ms = int(time.time() * 1000) - self.hour_start_ms
        return min(max(0, int(elapsed_ms / GRID_MS)), N_STEPS - 1)

    def get_window(self, step: int, scaler, seq_len: int = SEQ_LEN) -> np.ndarray:
        """Build scaled feature window [seq_len, N_FEATURES] up to current step."""
        grid = build_feature_grid(
            self._ticks,
            n_steps=N_STEPS,
            unix_ts=self.hour_start_ms // 1000,
        )  # [120, 40]
        flat_scaled = scaler.transform(grid.reshape(-1, N_FEATURES))
        grid_scaled = flat_scaled.reshape(N_STEPS, N_FEATURES).astype(np.float32)

        end   = min(step, N_STEPS)
        start = max(0, end - seq_len)
        win   = grid_scaled[start:end]
        if win.shape[0] < seq_len:
            pad = np.zeros((seq_len - win.shape[0], N_FEATURES), dtype=np.float32)
            win = np.concatenate([pad, win], axis=0)
        return win

    @property
    def open_price(self) -> Optional[float]:
        return self._ticks[0]["price"] if self._ticks else None

    @property
    def latest_price(self) -> Optional[float]:
        return self._ticks[-1]["price"] if self._ticks else None

    @property
    def n_ticks(self) -> int:
        return len(self._ticks)


# ── Polymarket REST helpers ───────────────────────────────────────────────────

def _find_active_btc_1h_market(
    session: requests.Session,
    verbose: bool = False,
    exclude_slugs: Optional[set] = None,
) -> tuple[Optional[dict], Optional[float]]:
    """Find the 1h BTC market that is CURRENTLY RUNNING (started, not yet ended).

    Returns (market_dict, earliest_future_start_ts).
    - market_dict: non-None when a running market is found.
    - earliest_future_start_ts: Unix timestamp of the soonest future market seen
      (not yet started). Caller uses this to smart-wait instead of retrying blindly.

    IMPORTANT: Polymarket always uses EST (UTC-5) in market slug names regardless
    of daylight saving time. During EDT (UTC-4), 20:00-21:00 UTC is labelled
    "4pm-et" (= 4pm EST), NOT "5pm-et" (= 5pm EDT). We therefore ALWAYS generate
    candidates for BOTH -4 and -5 offsets and deduplicate.

    Validation uses the API's actual endDate, not our time arithmetic, so a slug
    that exists but hasn't started yet is correctly skipped.

    Two-pass: pass 1 requires active=true, pass 2 drops the filter (catches
    markets in their final minutes where the flag may have cleared early).

    exclude_slugs: set of slugs already traded this session (re-entry prevention).
    """
    if exclude_slugs is None:
        exclude_slugs = set()
    now_ts  = time.time()
    now_utc = datetime.now(timezone.utc)
    cur_hour_start = now_utc.replace(minute=0, second=0, microsecond=0)
    next_hour      = cur_hour_start + timedelta(hours=1)

    # Build candidate slugs.
    # Always try BOTH -4 (EDT) and -5 (EST) — Polymarket uses EST naming year-round.
    # Deduplicate with a set so we never query the same slug twice.
    seen: set[str] = set()
    candidates: list[str] = []
    for off in (-4, -5):
        et_dt    = next_hour + timedelta(hours=off)
        h12      = et_dt.hour % 12 or 12
        am_pm    = "am" if et_dt.hour < 12 else "pm"
        mon_name = et_dt.strftime("%B").lower()
        day      = et_dt.day
        year     = et_dt.year
        for slug in (
            f"bitcoin-up-or-down-{mon_name}-{day}-{year}-{h12}{am_pm}-et",
            f"bitcoin-up-or-down-{mon_name}-{day}-{h12}{am_pm}-et",
        ):
            if slug not in seen:
                seen.add(slug)
                candidates.append(slug)

    if verbose:
        print(f"[paper_trader_1h] Current-hour candidates: {candidates}")

    # Track the earliest future-market start seen across all slug probes.
    # Used by run_forever to sleep until that time instead of retrying blindly.
    earliest_future_ts: list[Optional[float]] = [None]

    def _try_slug(slug: str, require_active: bool) -> Optional[dict]:
        # Skip slugs already traded this session
        if slug in exclude_slugs:
            if verbose:
                print(f"  {slug}  SKIP (already traded)")
            return None

        params = {"slug": slug}
        if require_active:
            params["active"] = "true"
        resp = session.get(f"{GAMMA_URL}/events", params=params, timeout=10.0)
        if verbose:
            print(f"  {slug}  HTTP {resp.status_code}")
        if resp.status_code == 429:
            if verbose:
                print(f"  {slug}  HTTP 429 (rate limited, backing off 5s)")
            time.sleep(5.0)
            return None
        if resp.status_code != 200:
            return None
        data  = resp.json()
        event = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else None)
        if not event:
            return None
        markets = event.get("markets", [])
        if not markets:
            return None
        m = markets[0]

        # Use the API's actual endDate — NOT our time arithmetic.
        # This is the only reliable way to know when the market really ends.
        end_date_str = m.get("endDate", "")
        if not end_date_str:
            return None
        try:
            api_end_ts = datetime.fromisoformat(
                end_date_str.replace("Z", "+00:00")
            ).timestamp()
        except Exception:
            return None

        market_start_ts = api_end_ts - 3600.0
        if market_start_ts > now_ts:
            # Record soonest future start so caller can smart-wait.
            if earliest_future_ts[0] is None or market_start_ts < earliest_future_ts[0]:
                earliest_future_ts[0] = market_start_ts
            if verbose:
                print(f"  {slug}  SKIP (starts in {(market_start_ts - now_ts)/60:.0f} min,"
                      f" endDate={end_date_str})")
            return None
        if api_end_ts < now_ts:
            if verbose:
                print(f"  {slug}  SKIP (already ended {(now_ts - api_end_ts)/60:.0f} min ago)")
            return None

        raw    = m.get("clobTokenIds", "[]")
        tokens = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(tokens, list) or not tokens:
            return None
        outcomes = m.get("outcomes", m.get("outcomeNames", []))
        yes_tok  = _pick_yes_token(tokens, outcomes)
        active   = m.get("active", m.get("isActive", "?"))
        mins_left = (api_end_ts - now_ts) / 60
        print(f"[paper_trader_1h] Found market: {slug}  active={active}  "
              f"{mins_left:.0f}min left  endDate={end_date_str}  YES={yes_tok[:12]}...")
        return {
            "slug":         slug,
            "endDateIso":   end_date_str,
            "clobTokenIds": tokens,
            "token_id_yes": yes_tok,
            "outcomes":     outcomes,
        }

    # Pass 1: active=true
    for slug in candidates:
        try:
            result = _try_slug(slug, require_active=True)
            if result:
                return result, None
        except Exception as e:
            if verbose:
                print(f"  {slug}: {e}")
        time.sleep(1.0)  # rate limit courtesy delay

    # Pass 2: no active filter (market may be in final minutes, flag can lag)
    for slug in candidates:
        try:
            result = _try_slug(slug, require_active=False)
            if result:
                return result, None
        except Exception as e:
            if verbose:
                print(f"  {slug}: {e}")
        time.sleep(1.0)  # rate limit courtesy delay

    return None, earliest_future_ts[0]


def _pick_yes_token(clob_ids: list, outcomes_raw) -> str:
    """Select the YES token ID from clobTokenIds using outcome names.

    Handles outcomes encoded as a JSON string or plain list.
    Checks for 'yes', 'up', 'higher' → that token is YES.
    Falls back to index 0 (Polymarket convention: YES is always first).
    """
    outcomes: list = []
    if isinstance(outcomes_raw, str):
        try:
            outcomes = json.loads(outcomes_raw)
        except Exception:
            pass
    elif isinstance(outcomes_raw, list):
        outcomes = outcomes_raw

    if outcomes and len(outcomes) == len(clob_ids):
        for idx, name in enumerate(outcomes):
            n = str(name).lower()
            if any(kw in n for kw in ("yes", "up", "higher")):
                return str(clob_ids[idx])

    return str(clob_ids[0])


def _get_yes_token_id(market: dict) -> Optional[str]:
    """Extract YES token ID from a market dict, preferring pre-resolved field."""
    # Preferred: set explicitly by _find_active_btc_1h_market using outcome names
    if market.get("token_id_yes"):
        return str(market["token_id_yes"])
    # Legacy tokens list (Gamma full market object)
    for tok in market.get("tokens", []):
        outcome = str(tok.get("outcome", "")).lower()
        if any(kw in outcome for kw in ("yes", "up", "higher", "1")):
            return tok.get("token_id") or tok.get("tokenId")
    # Last resort: first clobTokenId
    clob_ids = market.get("clobTokenIds", [])
    if clob_ids:
        return str(clob_ids[0])
    return None


def _get_yes_price(
    session: requests.Session,
    slug: str,
    yes_token_id: str,
    clob_ids: list,
    _diag: bool = False,
) -> Optional[float]:
    """Get live YES price from CLOB order book.

    Priority:
      1. CLOB /book — live L2 order book; same endpoint the WS client seeds from.
         Returns best_bid or (best_bid + best_ask) / 2.
      2. CLOB /midpoint — convenience endpoint.
      3. Gamma outcomePrices — STALE (only updated at market open, never refreshed).
         Used as last resort only.
    """
    def _price(lvl) -> float:
        return float(lvl["price"]) if isinstance(lvl, dict) else float(lvl[0])

    # Pass 1: CLOB /book — live L2 order book midpoint
    try:
        resp = session.get(
            f"{CLOB_URL}/book",
            params={"token_id": yes_token_id},
            timeout=5.0,
        )
        resp.raise_for_status()
        book     = resp.json()
        bids_raw = book.get("bids", []) or []
        asks_raw = book.get("asks", []) or []
        bids = sorted([_price(b) for b in bids_raw if b], reverse=True)
        asks = sorted([_price(a) for a in asks_raw if a])
        if _diag:
            print(f"  [price diag] CLOB /book  bids={bids[:3]}  asks={asks[:3]}")
        if bids and asks:
            return (bids[0] + asks[0]) / 2.0
        if bids:   # one-sided — near resolution, only buyers remain
            if _diag:
                print(f"  [price diag] CLOB /book  one-sided (bids only) best={bids[0]:.3f}")
            return bids[0]
        if asks:
            if _diag:
                print(f"  [price diag] CLOB /book  one-sided (asks only) best={asks[0]:.3f}")
            return asks[0]
        # Empty book — market may be halted or not yet seeded
        if _diag:
            print(f"  [price diag] CLOB /book  EMPTY (no bids or asks) — falling through")
    except Exception as e:
        if _diag:
            print(f"  [price diag] CLOB /book  error: {e}")

    # Pass 2: CLOB /midpoint
    try:
        resp = session.get(
            f"{CLOB_URL}/midpoint",
            params={"token_id": yes_token_id},
            timeout=5.0,
        )
        resp.raise_for_status()
        mid = resp.json().get("mid")
        if _diag:
            print(f"  [price diag] CLOB /midpoint  mid={mid}")
        if mid is not None:
            return float(mid)
    except Exception as e:
        if _diag:
            print(f"  [price diag] CLOB /midpoint  error: {e}")

    # Pass 3: Gamma outcomePrices (STALE — last resort only)
    try:
        resp = session.get(
            f"{GAMMA_URL}/events",
            params={"slug": slug},
            timeout=5.0,
        )
        if resp.status_code == 200:
            data  = resp.json()
            event = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else None)
            if event:
                mkts = event.get("markets", [])
                if mkts:
                    m          = mkts[0]
                    prices_raw = m.get("outcomePrices", "[]")
                    tokens_raw = m.get("clobTokenIds",  "[]")
                    if isinstance(prices_raw, str):
                        prices_raw = json.loads(prices_raw)
                    if isinstance(tokens_raw, str):
                        tokens_raw = json.loads(tokens_raw)
                    if isinstance(prices_raw, list) and isinstance(tokens_raw, list):
                        for idx, tok in enumerate(tokens_raw):
                            if str(tok) == str(yes_token_id) and idx < len(prices_raw):
                                p = float(prices_raw[idx])
                                if _diag:
                                    print(f"  [price diag] Gamma outcomePrices[{idx}]={p}  (STALE)")
                                return p
                        outcomes = m.get("outcomes", m.get("outcomeNames", "[]"))
                        if isinstance(outcomes, str):
                            outcomes = json.loads(outcomes)
                        if isinstance(outcomes, list) and len(outcomes) == len(prices_raw):
                            for idx, name in enumerate(outcomes):
                                if any(kw in str(name).lower() for kw in ("yes", "up", "higher")):
                                    p = float(prices_raw[idx])
                                    if _diag:
                                        print(f"  [price diag] Gamma outcomePrices by name[{idx}]={p}  (STALE)")
                                    return p
    except Exception as e:
        if _diag:
            print(f"  [price diag] Gamma outcomePrices  error: {e}")

    return None


# ── Strategy params builder ───────────────────────────────────────────────────

def _build_strategy_params(config: Config) -> StrategyParams:
    live_cfg = config.raw.get("live", {})
    bt_cfg   = config.raw.get("backtest", {})

    def _g(key, default):
        return live_cfg.get(key, bt_cfg.get(key, default))

    return StrategyParams(
        target_type="resolution",
        is_maker=False,
        enforce_zone=bool(_g("enforce_price_zone", True)),
        sym_zone_min=float(_g("symmetric_zone_min", 0.15)),
        sym_zone_max=float(_g("symmetric_zone_max", 0.85)),
        edge_threshold=float(_g("edge_threshold", 0.02)),
        long_edge_threshold=float(_g("long_edge_threshold", 0.02)),
        short_edge_threshold=float(_g("short_edge_threshold", 0.02)),
        max_divergence=float(_g("max_divergence_threshold", 0.22)),
        entropy_threshold=float(_g("entropy_threshold", 0.69)),
        long_entropy_threshold=float(_g("long_entropy_threshold", 0.69)),
        long_yes_min=float(_g("long_yes_min", 0.0)),
        short_yes_max=float(_g("short_yes_max", 1.0)),
        allow_long=True,
        allow_short=True,
        consec_required=int(_g("consecutive_signals_required", 1)),
        use_regime_filter=False,
        regime_yes_threshold=float(_g("regime_yes_threshold", 0.60)),
        regime_no_threshold=float(_g("regime_no_threshold", 0.40)),
        snr_threshold=float(_g("snr_abstention_threshold", 0.0)),
        breakeven_margin=float(_g("breakeven_margin", 0.0)),
        conviction_floor=float(_g("conviction_floor", 0.02)),
    )


# ── PaperTrader1h ─────────────────────────────────────────────────────────────

class PaperTrader1h:
    """1-hour BTC prediction paper trader.

    Signal:     Model A P(BTC up) from Binance 30s-binned features
    Strategy:   trade in the 24-33 min window when model has 70%+ accuracy
                and Polymarket hasn't priced it in yet
    Sizing:     fractional Kelly with drawdown guard + calibration correction
    Settlement: Binance first-tick vs last-tick price comparison at hour end
    """

    def __init__(self, config: Config):
        self.config     = config
        live_cfg        = config.raw.get("live", {})
        bt_cfg          = config.raw.get("backtest", {})

        def _g(key, default):
            return live_cfg.get(key, bt_cfg.get(key, default))

        self.device           = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.artifacts_dir    = config.artifacts_root / "hourly"
        self.starting_balance = float(_g("starting_balance", 100.0))
        self.balance          = self.starting_balance
        self.peak_balance     = self.balance

        self.kelly_frac       = float(_g("kelly_fraction", 0.20))
        self.per_trade_frac   = float(_g("per_trade_position_fraction", 0.03))
        self.min_bet_dollars  = float(_g("min_bet_dollars", 1.0))
        self.kelly_p_cap      = float(_g("kelly_p_cap", 0.85))
        self.dd_reduce        = float(_g("dd_reduce_threshold", 0.05))
        self.dd_hard          = float(_g("dd_hard_threshold", 0.10))
        self.max_trades       = min(int(_g("max_trades_per_market", 3)), 3)
        self.use_conviction   = bool(_g("use_conviction_scaling", True))
        self.conv_min         = float(_g("conviction_min_scale", 0.5))
        self.conv_max         = float(_g("conviction_max_scale", 1.2))

        h_cfg_l                  = config.raw.get("hourly", {})
        h_strat                  = h_cfg_l.get("strategy", {})
        self.agreement_mode      = h_strat.get("mode", "contrarian") == "agreement"
        self.agreement_min_conf  = float(h_strat.get("model_min_confidence", 0.10))
        self.agreement_mkt_zone  = h_strat.get("market_zone", [0.30, 0.70])

        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})
        self.strategy_params = _build_strategy_params(config)

        print(f"[paper_trader_1h] Loading Model A from {self.artifacts_dir}...")
        self.bundle_a = load_model_a_bundle(self.artifacts_dir, device=self.device)

        dash_cfg = config.raw.get("dashboard", {})
        self._state_writer: Optional[DashboardStateWriter] = None
        if bool(dash_cfg.get("enabled", True)):
            try:
                self._state_writer = DashboardStateWriter(
                    state_dir=config.dashboard_state_dir,
                    mode="paper-1h",
                    label="Paper Trader 1H",
                    starting_balance=self.starting_balance,
                    write_interval_seconds=float(dash_cfg.get("state_write_interval_seconds", 1.0)),
                    history_retention_days=int(dash_cfg.get("history_retention_days", 7)),
                    stable_id="paper-1h",
                )
            except Exception as e:
                print(f"[paper_trader_1h] Dashboard init failed: {e}")
                self._state_writer = None

        # Per-market chart history for dashboard
        self._position_value_history: list = []
        self._btc_price_history: list = []
        self._btc_entry_price: Optional[float] = None

        # Re-entry prevention: track slugs traded this session
        self._traded_slugs: set[str] = set()

        self.trades_log: list[dict]   = []
        self.equity_curve: list[float] = [self.balance]

        self._csv_trades = self.artifacts_dir / "paper_trades_1h.csv"
        self._csv_equity = self.artifacts_dir / "paper_equity_1h.csv"
        self._init_csv()

        self._n_wins   = 0
        self._n_losses = 0

        self._print_banner()
        if self._state_writer is not None:
            print(f"  Dashboard  {config.dashboard_state_dir / (self._state_writer.bot_id + '.json')}")
        print(f"[paper_trader_1h] Ready. Balance={_W}${self.balance:.2f}{_X}, device={self.device}")

    # ── Banner & status line ──────────────────────────────────────────────────

    def _print_banner(self) -> None:
        sp  = self.strategy_params
        w   = 70
        print("=" * w)
        print(f"{'NN POLY-BOT 1H -- PAPER TRADER (Model A)':^{w}}")
        print("=" * w)
        print(f"  Model     5-member ensemble (TCN-Transformer x3 + TCN-deep + Transformer)")
        print(f"  Device    {self.device}")
        print(f"  Balance   ${self.balance:.2f}  kelly={self.kelly_frac:.2f}  "
              f"per_trade={self.per_trade_frac*100:.0f}%  kelly_p_cap={self.kelly_p_cap:.2f}")
        print(f"  DD Guard  reduce@{self.dd_reduce*100:.0f}%  hard@{self.dd_hard*100:.0f}%")
        print(f"  Trade win step {SEQ_LEN} - {MAX_EVAL_STEP}  "
              f"(min {SEQ_LEN*30//60} min - max {MAX_EVAL_STEP*30//60} min into hour)")
        print(f"  Zone      [{sp.sym_zone_min:.2f}, {sp.sym_zone_max:.2f}]  "
              f"edge={sp.edge_threshold:.2f}  max_div={sp.max_divergence:.2f}")
        print(f"  Entropy   <{sp.entropy_threshold:.3f}")
        print(f"  Fee       {TAKER_FEE*100:.0f}% taker")
        print("=" * w)

    def _status_line(
        self, *,
        step: int, yes_price: float,
        pred_raw: float, pred_cal: float, snr: float,
        decision: str, n_ticks: int,
        market_trades: list,
        btc_price: Optional[float] = None,
    ) -> None:
        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

        # Open positions: raw mark-to-market value and total invested (cost+fee)
        open_trades = [t for t in market_trades if t.get("won") is None]
        pos_value    = 0.0
        total_invested = 0.0
        for t in open_trades:
            if t["action"] == "LONG":
                pos_value += t["shares"] * yes_price
            else:
                pos_value += t["shares"] * (1.0 - yes_price)
            total_invested += t["cost"] + t["fee"]

        net_value = self.balance + pos_value
        ret_pct   = (net_value - self.starting_balance) / self.starting_balance * 100
        ret_clr   = _G if ret_pct >= 0 else _R
        dd_pct    = (self.peak_balance - net_value) / max(self.peak_balance, 1e-9) * 100

        # Balance / position suffix
        if open_trades:
            delta     = pos_value - total_invested
            delta_clr = _G if delta >= 0 else _R
            bal_str   = (f"{_W}${self.balance:.2f}{_X} "
                         f"pos:${pos_value:.2f} "
                         f"{delta_clr}[{delta:+.2f}]{_X}"
                         f"{ret_clr}({ret_pct:+.1f}%){_X}")
        else:
            bal_str = f"{_W}${self.balance:.2f}{_X}{ret_clr}({ret_pct:+.1f}%){_X}"

        # Decision color: WAIT/LATE dim, HOLD yellow, LONG green, SHORT cyan
        if decision in ("WAIT", "LATE"):
            d_clr = _DIM
        elif decision == "HOLD":
            d_clr = _Y
        elif decision == "LONG":
            d_clr = _G
        else:
            d_clr = _C
        d_str = f"{d_clr}{decision:<5}{_X}"

        n_t = self._n_wins + self._n_losses
        hr  = f"{self._n_wins/n_t*100:.0f}%" if n_t > 0 else "--"

        # Progress bar: 12 chars, filled up to current step / N_STEPS
        BAR_W     = 12
        filled    = int(step / N_STEPS * BAR_W)
        bar       = "#" * filled + "." * (BAR_W - filled)
        mins_in   = step * 30 // 60
        in_window = SEQ_LEN <= step <= MAX_EVAL_STEP
        bar_clr   = _G if in_window else _DIM
        bar_str   = f"{bar_clr}[{bar}]{_X} {mins_in}m"

        # BTC price display
        btc_str = f" BTC:{btc_price:.0f}" if btc_price is not None else ""

        line = (
            f"[{now_str}]{btc_str} "
            f"{bal_str} DD:{dd_pct:.1f}% | "
            f"{bar_str} s{step:03d} YES:{yes_price:.3f} raw:{pred_raw:.3f} cal:{pred_cal:.3f} snr:{snr:.2f} | "
            f"Sig:{d_str} pos:{len(open_trades)} | "
            f"W:{self._n_wins} L:{self._n_losses} HR:{hr} | "
            f"ticks:{n_ticks}"
        )
        sys.stdout.write(f"\r\033[K{line}")
        sys.stdout.flush()

    # ── CSV logging ───────────────────────────────────────────────────────────

    def _init_csv(self) -> None:
        if not self._csv_trades.exists():
            with open(self._csv_trades, "w", newline="") as f:
                csv.writer(f).writerow([
                    "timestamp", "slug", "step", "action",
                    "pred_raw", "pred_cal", "entry_price", "shares",
                    "cost", "fee", "won", "pnl", "balance",
                ])
        if not self._csv_equity.exists():
            with open(self._csv_equity, "w", newline="") as f:
                csv.writer(f).writerow([
                    "timestamp", "slug", "balance", "n_trades", "market_pnl",
                ])

    def _log_trade(self, trade: dict) -> None:
        with open(self._csv_trades, "a", newline="") as f:
            csv.writer(f).writerow([
                trade.get("timestamp", ""),  trade.get("slug", ""),
                trade.get("step", ""),        trade.get("action", ""),
                f"{trade.get('pred_raw', 0):.4f}",  f"{trade.get('pred_cal', 0):.4f}",
                f"{trade.get('entry_price', 0):.4f}", f"{trade.get('shares', 0):.2f}",
                f"{trade.get('cost', 0):.4f}",  f"{trade.get('fee', 0):.4f}",
                trade.get("won", ""),            f"{trade.get('pnl', 0):.4f}",
                f"{trade.get('balance', 0):.4f}",
            ])

    def _log_equity(self, slug: str, market_pnl: float, n_trades: int) -> None:
        with open(self._csv_equity, "a", newline="") as f:
            csv.writer(f).writerow([
                datetime.now(timezone.utc).isoformat(),
                slug, f"{self.balance:.4f}", n_trades, f"{market_pnl:.4f}",
            ])

    # ── Sizing ────────────────────────────────────────────────────────────────

    def _size_trade(self, pred_cal: float, current_yes: float, action: str) -> float:
        """Return shares to buy (0.0 if below minimum). Uses correct risk engine signatures."""
        dd_kelly = compute_dd_kelly(
            kelly_fraction=self.kelly_frac,
            use_drawdown_guard=True,
            peak_bankroll=self.peak_balance,
            bankroll=self.balance,
            dd_reduce_threshold=self.dd_reduce,
            dd_hard_threshold=self.dd_hard,
        )

        if self.use_conviction:
            dd_kelly = scale_kelly_by_conviction(
                dd_kelly, pred_cal,
                min_scale=self.conv_min,
                max_scale=self.conv_max,
            )

        eff_p, price_used = compute_effective_probability(
            decision=action,
            pred_value=pred_cal,
            yes_price=current_yes,
            edge_threshold_long=self.strategy_params.long_edge_threshold,
            edge_threshold_short=self.strategy_params.short_edge_threshold,
            adaptive_kelly=True,
            kelly_p_cap=self.kelly_p_cap,
        )

        return compute_bet_size(
            p=eff_p,
            price=price_used,
            bankroll=self.balance,
            bankroll_at_start=self.balance,
            kelly_fraction=dd_kelly,
            max_position_fraction=self.per_trade_frac,
            min_bet_dollars=self.min_bet_dollars,
            min_shares=5.0,
            share_rounding=0.1,
        )

    # ── Market loop ───────────────────────────────────────────────────────────

    def run_market(self, market: dict) -> float:
        """Run one 1-hour market from start to settlement. Returns market PnL."""
        slug       = market.get("slug", market.get("market_slug", "unknown"))
        yes_tok_id = _get_yes_token_id(market)
        end_iso    = market.get("endDateIso", market.get("end_date_iso", ""))

        try:
            end_ts        = datetime.fromisoformat(end_iso.replace("Z", "+00:00")).timestamp()
            hour_start_s  = int(end_ts) - 3600
        except Exception:
            hour_start_s  = int(time.time() // 3600) * 3600

        hour_start_ms = hour_start_s * 1000

        print(f"\n[paper_trader_1h] Market: {slug}")
        print(f"  Hour start: {datetime.fromtimestamp(hour_start_s, tz=timezone.utc):%Y-%m-%d %H:%M UTC}")
        if yes_tok_id:
            print(f"  YES token: {yes_tok_id[:16]}...")
        else:
            print(f"  YES token: not found (YES price will default to 0.50)")

        # Wait if the hour hasn't started yet
        wait_s = (hour_start_ms - int(time.time() * 1000)) / 1000.0
        if wait_s > 5:
            print(f"  Waiting {wait_s:.0f}s for hour to start...")
            time.sleep(max(0, wait_s - 3))

        ENTRY_COOLDOWN_STEPS = 10  # 10 × 30s = 5-minute pause between entries

        binance           = BinanceClient()
        grid              = LiveGrid1h(binance, hour_start_ms)
        market_trades     : list[dict] = []
        consecutive_dir   : Optional[str] = None
        consecutive_count : int = 0
        last_entry_step   : int = -(ENTRY_COOLDOWN_STEPS + 1)  # allow first entry immediately
        _first_poll       : bool = True

        # Fix 2: YES price staleness tracking
        _clob_ids       = market.get("clobTokenIds", [])
        _last_good_yes  : Optional[float] = None
        _last_yes_ts    : float = 0.0
        _price_miss_count: int = 0
        YES_STALE_SECS  = 90.0

        # Fix 3: display variables — shown in status even before trade window
        pred_raw_display : float = 0.0
        pred_cal_display : float = 0.0
        snr_display      : float = 0.0
        decision_display : str   = "WAIT"

        # Dashboard chart history for this market
        self._position_value_history = []
        self._btc_price_history      = []
        self._btc_entry_price        = None

        # Diagnostic: fetch YES price once at startup so we can verify it's correct
        if yes_tok_id:
            _p0 = _get_yes_price(self._session, slug, yes_tok_id, _clob_ids, _diag=True)
            if _p0 is not None:
                print(f"  YES price (initial):  {_p0:.4f}")
                _last_good_yes = _p0
                _last_yes_ts   = time.time()
            else:
                print(f"  YES price (initial):  unavailable (all sources failed) — will retry each step")

        while True:
            step = grid.poll()
            now  = int(time.time() * 1000)

            if now >= hour_start_ms + MARKET_MS:
                break

            # Detect late joins on the first iteration; log BTC open price (PTB equivalent)
            if _first_poll:
                _first_poll = False
                btc_open = grid.open_price
                if btc_open is not None:
                    print(f"  BTC hour-open (PTB): ${btc_open:,.2f}  (first Binance tick of this candle)")
                if step > MAX_EVAL_STEP:
                    mins_in = step * 30 // 60
                    print(f"  [LATE JOIN] Arrived at step={step} ({mins_in} min in) — "
                          f"trading window already closed (max={MAX_EVAL_STEP}). "
                          f"Watching to settlement only.")

            # Fix 2: Get YES price with staleness tracking
            current_yes: float = 0.5
            if yes_tok_id:
                p = _get_yes_price(self._session, slug, yes_tok_id, _clob_ids)
                if p is not None:
                    current_yes      = float(p)
                    _last_good_yes   = current_yes
                    _last_yes_ts     = time.time()
                    _price_miss_count = 0
                else:
                    _price_miss_count += 1
                    age = time.time() - _last_yes_ts
                    if _last_good_yes is not None and age < YES_STALE_SECS:
                        current_yes = _last_good_yes  # reuse recent good price
                    else:
                        current_yes = 0.5  # truly stale, fall back
                    if _price_miss_count == 3:
                        sys.stdout.write("\n")
                        print(f"  [WARN] YES price unavailable for {_price_miss_count} consecutive polls "
                              f"(age={age:.0f}s, using {'last={:.3f}'.format(_last_good_yes) if _last_good_yes is not None else '0.50'})")

            # Capture BTC price for display/dashboard
            btc_live = grid.latest_price

            # ── Inference + entry ──────────────────────────────────────────────
            can_trade = (
                step >= SEQ_LEN
                and step <= MAX_EVAL_STEP
                and len(market_trades) < self.max_trades
                and step >= last_entry_step + ENTRY_COOLDOWN_STEPS
                and grid.n_ticks >= 10
                and self.bundle_a.scaler is not None
            )

            if can_trade:
                win      = grid.get_window(step, self.bundle_a.scaler)
                res      = infer_model_a(self.bundle_a, win)
                pred_raw = res["pred_yes"]
                pred_cal = pred_raw  # Platt calibration already applied in inference_1h
                snr      = res["snr"]

                # Update display vars
                pred_raw_display = pred_raw
                pred_cal_display = pred_cal
                snr_display      = snr

                decision_result = decide_trade_action(
                    pred_value=pred_raw,
                    current_price=current_yes,
                    config=self.config,
                    params=self.strategy_params,
                    streak_direction=consecutive_dir,
                    streak_count=consecutive_count,
                    snr=snr,
                )
                action = decision_result.decision

                # Winning-side filter: only buy the side the model thinks will win.
                # Prevents "long shot" entries where edge_yes > threshold even though
                # pred_raw < 0.5 (model actually predicts NO/down).
                if action == "LONG" and pred_raw <= 0.5:
                    action = "HOLD"
                elif action == "SHORT" and pred_raw >= 0.5:
                    action = "HOLD"

                # Min share price filter: only trade if the share being purchased costs >= $0.50.
                # Eliminates long-shot bias — cheap shares are systematically overpriced by the market.
                if action == "LONG" and current_yes < 0.50:
                    action = "HOLD"
                elif action == "SHORT" and (1.0 - current_yes) < 0.50:
                    action = "HOLD"

                # Phase 3: Agreement filter — trade WITH market only when model agrees
                if self.agreement_mode and action != "HOLD":
                    _model_up  = pred_raw > 0.5
                    _market_up = current_yes > 0.5
                    if _model_up != _market_up:
                        action = "HOLD"
                    elif abs(pred_raw - 0.5) < self.agreement_min_conf:
                        action = "HOLD"
                    elif (current_yes < self.agreement_mkt_zone[0]
                          or current_yes > self.agreement_mkt_zone[1]):
                        action = "HOLD"

                decision_display = action

                if action != "HOLD":
                    is_long   = (action == "LONG")
                    bet_price = current_yes if is_long else (1.0 - current_yes)
                    shares    = self._size_trade(pred_cal, current_yes, action)
                    cost      = shares * bet_price
                    fee       = cost * TAKER_FEE

                    if shares >= 5 and cost >= self.min_bet_dollars:
                        ts = datetime.now(timezone.utc).isoformat()
                        last_entry_step = step
                        if self._btc_entry_price is None:
                            self._btc_entry_price = btc_live
                        # Print trade entry on its own line (flush status line first)
                        sys.stdout.write("\n")
                        a_clr = _G if is_long else _C
                        print(f"  +-- ENTRY {_col(action, a_clr)} "
                              f"step={step} yes={current_yes:.3f} "
                              f"pred={pred_raw:.3f} cal={pred_cal:.3f} "
                              f"shares={shares:.1f} cost=${cost:.2f} fee=${fee:.3f}")
                        trade = {
                            "timestamp":   ts,
                            "slug":        slug,
                            "step":        step,
                            "action":      action,
                            "pred_raw":    pred_raw,
                            "pred_cal":    pred_cal,
                            "entry_price": bet_price,
                            "shares":      shares,
                            "cost":        cost,
                            "fee":         fee,
                            "won":         None,
                            "pnl":         0.0,
                            "balance":     self.balance,
                        }
                        market_trades.append(trade)
                        self.trades_log.append(trade)
                        self.balance -= (cost + fee)

                    if consecutive_dir == action:
                        consecutive_count += 1
                    else:
                        consecutive_dir   = action
                        consecutive_count = 1

            else:
                # Outside can_trade: set display decision
                if step < SEQ_LEN:
                    decision_display = "WAIT"
                elif step > MAX_EVAL_STEP:
                    decision_display = "LATE"
                else:
                    decision_display = "HOLD"

            # Fix 3: status line every step (not just in can_trade block)
            self._status_line(
                step=step, yes_price=current_yes,
                pred_raw=pred_raw_display, pred_cal=pred_cal_display, snr=snr_display,
                decision=decision_display, n_ticks=grid.n_ticks,
                market_trades=market_trades,
                btc_price=btc_live,
            )

            # Dashboard chart history
            if btc_live is not None:
                self._btc_price_history.append({"ts": time.time(), "v": btc_live})
            # Compute current position mark value for chart
            pos_val = sum(
                (t["shares"] * current_yes if t["action"] == "LONG" else t["shares"] * (1.0 - current_yes))
                for t in market_trades if t.get("won") is None
            )
            self._position_value_history.append({"ts": time.time(), "v": pos_val})

            # Fix 4: Dashboard update
            if self._state_writer:
                try:
                    mkt_state = self._state_writer.build_market_state(
                        slug=slug,
                        end_ts=hour_start_s + 3600,
                        yes_price=current_yes,
                        btc_price=btc_live,
                        btc_entry_price=self._btc_entry_price,
                        position_history=self._position_value_history[-200:],
                        btc_history=self._btc_price_history[-200:],
                        open_positions=[
                            {"action": t["action"], "shares": t["shares"],
                             "entry_price": t["entry_price"], "step": t["step"]}
                            for t in market_trades if t.get("won") is None
                        ],
                    )
                    n_t    = self._n_wins + self._n_losses
                    hr_val = self._n_wins / n_t if n_t > 0 else None
                    self._state_writer.update(
                        balance=self.balance,
                        peak_balance=self.peak_balance,
                        current_market=mkt_state,
                        session_stats={
                            "n_wins":    self._n_wins,
                            "n_losses":  self._n_losses,
                            "hit_rate":  round(hr_val, 3) if hr_val is not None else None,
                            "n_markets": len(self._traded_slugs),
                        },
                        model_info={"step": step, "pred_cal": round(pred_cal_display, 4)},
                    )
                except Exception:
                    pass

            # Sleep to next 30s bin boundary
            elapsed_in_hour = int(time.time() * 1000) - hour_start_ms
            elapsed_in_step = elapsed_in_hour % GRID_MS
            sleep_ms        = max(500, GRID_MS - elapsed_in_step - 300)
            time.sleep(sleep_ms / 1000.0)

        # ── Settle from Binance prices ─────────────────────────────────────────
        sys.stdout.write("\n")  # end status line
        print(f"[paper_trader_1h] Hour ended ({grid.n_ticks} ticks collected).")
        open_p  = grid.open_price
        close_p = grid.latest_price

        if open_p is None or close_p is None:
            print(f"[paper_trader_1h] No Binance data, cannot settle {slug}")
            return 0.0

        resolution_yes = close_p > open_p
        outcome_str    = _col("YES (BTC up)", _G) if resolution_yes else _col("NO  (BTC down)", _R)

        market_pnl = 0.0
        for trade in market_trades:
            is_long = (trade["action"] == "LONG")
            won     = resolution_yes if is_long else (not resolution_yes)
            payout  = trade["shares"] * 1.0 if won else 0.0
            pnl     = payout - trade["cost"] - trade["fee"]
            trade["won"]     = won
            trade["pnl"]     = pnl
            self.balance    += payout  # cost+fee already deducted at entry
            if self.balance > self.peak_balance:
                self.peak_balance = self.balance
            trade["balance"] = self.balance
            market_pnl      += pnl
            if pnl > 0:
                self._n_wins   += 1
            elif pnl < 0:
                self._n_losses += 1
            self._log_trade(trade)

        # Settlement box
        ret_pct  = (self.balance - self.starting_balance) / self.starting_balance * 100
        ret_clr  = _G if ret_pct >= 0 else _R
        pnl_clr  = _G if market_pnl >= 0 else _R
        n_t      = self._n_wins + self._n_losses
        hr_str   = f"{self._n_wins/n_t*100:.0f}%" if n_t > 0 else "--"
        sys.stdout.write("\n")
        print(f"+{'-'*66}+")
        print(f"| SETTLED  {slug[:57]:<57} |")
        print(f"| Outcome: {outcome_str}   BTC {open_p:.2f} -> {close_p:.2f}  "
              f"({(close_p-open_p)/open_p*100:+.2f}%)")
        if market_trades:
            t = market_trades[0]
            print(f"| Trade:   {t['action']:<6} cost=${t['cost']:.2f}  "
                  f"pnl={pnl_clr}${market_pnl:+.3f}{_X}  "
                  f"ticks={grid.n_ticks}")
        else:
            print(f"| No trades this market  (ticks={grid.n_ticks})")
        print(f"| Balance: {_W}${self.balance:.2f}{_X} "
              f"{ret_clr}({ret_pct:+.1f}%){_X}  "
              f"Wins:{_G}{self._n_wins}{_X}  Losses:{_R}{self._n_losses}{_X}  "
              f"HR:{hr_str}")
        print(f"+{'-'*66}+")

        self.equity_curve.append(self.balance)
        self._log_equity(slug, market_pnl, len(market_trades))
        return market_pnl

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run_forever(self) -> None:
        """Discover and trade 1h markets continuously.

        Timing facts:
          - Polymarket 1h BTC markets run back-to-back with no gap: when X ends at T,
            the next starts at T. After run_market() returns we're at the top of the
            hour — sleep 30s for the Gamma API to register the new market, then retry.
          - If a future market is detected (not yet open), sleep until it opens.
            This handles the common case where the current market was already traded
            and the next one hasn't started yet (e.g., 30 min wait between markets).
          - Fall back to retrying every 60s only for genuine mid-hour API failures
            (no market found at all, not even a future one).
        """
        print("[paper_trader_1h] Starting continuous trading loop...")
        _miss_count = 0
        while True:
            # First miss: quiet. Second+ miss: verbose so we can see what slugs are tried.
            market, future_start_ts = _find_active_btc_1h_market(
                self._session,
                verbose=(_miss_count > 0),
                exclude_slugs=self._traded_slugs,
            )

            if not market:
                _miss_count += 1
                now_utc = datetime.now(timezone.utc)
                secs_into_hour  = now_utc.minute * 60 + now_utc.second
                secs_to_next_hr = 3600 - secs_into_hour

                if future_start_ts is not None:
                    # A real market was found but hasn't started yet.
                    # Sleep until it opens (+ 5s buffer) rather than retrying every minute.
                    wait = max(10.0, future_start_ts - time.time() + 5.0)
                    if wait <= 3700:  # sanity cap: never sleep more than ~1h
                        start_str = datetime.fromtimestamp(
                            future_start_ts, tz=timezone.utc
                        ).strftime("%H:%M UTC")
                        print(f"\n[paper_trader_1h] No market (attempt {_miss_count}). "
                              f"Next market opens at {start_str} — waiting {wait:.0f}s...")
                        time.sleep(wait)
                        continue
                    # Unreasonably far future — fall through to normal retry logic

                if secs_to_next_hr <= 180:
                    # Final 3 min of the hour — genuinely between markets.
                    # Wait until 30s after the new hour starts so Gamma can update.
                    wait = secs_to_next_hr + 30
                    next_hr_str = (now_utc.replace(minute=0, second=0, microsecond=0)
                                   + timedelta(hours=1)).strftime("%H:%M UTC")
                    print(f"\n[paper_trader_1h] No market (attempt {_miss_count}). "
                          f"Near hour boundary — waiting {wait:.0f}s for {next_hr_str}...")
                    time.sleep(max(30, wait))
                else:
                    # Mid-hour miss — transient API issue. Retry quickly.
                    print(f"\n[paper_trader_1h] No market (attempt {_miss_count}). "
                          f"Retrying in 60s... ({secs_into_hour//60}m into hour)")
                    time.sleep(60)
                continue

            _miss_count = 0
            slug = market.get("slug", "unknown")
            try:
                self.run_market(market)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"[paper_trader_1h] Error in run_market: {e}")
                import traceback; traceback.print_exc()
            finally:
                # Mark slug as traded regardless of error — prevent re-entry
                self._traded_slugs.add(slug)

            # Print session summary
            settled   = [t for t in self.trades_log if t.get("won") is not None]
            total_pnl = sum(t["pnl"] for t in settled)
            ret_pct   = (self.balance - self.starting_balance) / self.starting_balance * 100
            hr_str    = f"{self._n_wins/(self._n_wins+self._n_losses)*100:.0f}%" if (self._n_wins+self._n_losses) > 0 else "--"
            ret_clr   = _G if ret_pct >= 0 else _R
            print(f"\n[paper_trader_1h] === Session summary ===")
            print(f"  Balance:   {_W}${self.balance:.2f}{_X} {ret_clr}({ret_pct:+.1f}%){_X}  "
                  f"(start=${self.starting_balance:.2f})")
            print(f"  Total PnL: {(_G if total_pnl>=0 else _R)}${total_pnl:+.2f}{_X}")
            print(f"  Trades:    {len(settled)}  Wins:{_G}{self._n_wins}{_X}  "
                  f"Losses:{_R}{self._n_losses}{_X}  HR:{hr_str}")
            print(f"  Markets:   {len(self._traded_slugs)} traded this session")

            # 1h markets are back-to-back: next market starts the moment this one ended.
            # Sleep 30s to let Gamma register the new market, then retry immediately.
            print("[paper_trader_1h] Sleeping 30s then checking for next market...")
            time.sleep(30)


if __name__ == "__main__":
    config        = load_config()
    artifacts_dir = config.artifacts_root / "hourly"

    required = [
        artifacts_dir / "model_a_member_0.pt",
        artifacts_dir / "model_a_scaler.pkl",
        artifacts_dir / "model_a_platt.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("[paper_trader_1h] Missing artifacts — run training first:")
        for m in missing:
            print(f"  {m}")
        print("  python -m NN_Poly_bot.hourly.preprocess_1h")
        print("  python -m NN_Poly_bot.hourly.train_model_a")
        sys.exit(1)

    trader = PaperTrader1h(config)
    try:
        trader.run_forever()
    except KeyboardInterrupt:
        print("\n[paper_trader_1h] Stopped by user.")
        settled   = [t for t in trader.trades_log if t.get("won") is not None]
        total_pnl = sum(t["pnl"] for t in settled)
        print(f"  Final balance: ${trader.balance:.2f}  |  Total PnL: ${total_pnl:+.2f}")
        print(f"  Trades logged to: {trader._csv_trades}")
    finally:
        if trader._state_writer is not None:
            trader._state_writer.cleanup()
