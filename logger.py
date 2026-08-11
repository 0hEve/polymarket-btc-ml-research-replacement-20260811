"""
polybot.py — BTC 5-minute, 15-minute & 1-hour up/down market logger
     + L2 order book streaming for the active 5m market
=====================================================================

Outputs
-------
btc_5m_logs/
    Binance_5m_btcusd_ticks
    Binance_5m_btcusd_ob
    full_ticks/          <- per-market tick JSON files
    order_books/         <- per-market L2 order book snapshot JSON files
    market_summaries.json

btc_15m_logs/
    full_ticks/          <- per-market tick JSON files
    order_books/         <- per-market L2 order book snapshot JSON files
    market_summaries.json

btc_1h_logs/
    full_ticks/          <- per-market tick JSON files
    order_books/         <- per-market L2 order book snapshot JSON files
    market_summaries.json

Rules
-----
- Summaries are ONLY written when the FINAL tick's winning side exceeds 0.90.
- If the final tick does NOT exceed 0.90 on either side, we do NOT write to
  summaries — instead we wait for an official Polymarket resolution via API.
- Terminal output and graph broadcasting (port 65432) are 5-minute only.
- L2 order book snapshots are broadcast alongside price ticks on port 65432.

Broadcast message types (newline-delimited JSON on port 65432)
--------------------------------------------------------------
  Price tick:    {"type": "tick",    "slug": "...", "t": ms, "y": 0.55, "n": 0.45}
  Order book:    {"type": "book",    "slug": "...", "t": ms,
                  "yes_bids": [[price, size], ...],  "yes_asks": [[price, size], ...],
                  "no_bids":  [[price, size], ...],  "no_asks":  [[price, size], ...]}

Usage: python polybot.py
"""

import asyncio
import aiohttp
import websockets
import json
import math
import re
import socket
import sys
import threading
import time
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

BASE_5M_DIR  = Path("logs/btc_5m_logs")
FULL_5M_DIR  = BASE_5M_DIR / "full_ticks"
OB_5M_DIR    = BASE_5M_DIR / "order_books"
SUMMARY_5M   = BASE_5M_DIR / "market_summaries.json"

BASE_15M_DIR = Path("logs/btc_15m_logs")
FULL_15M_DIR = BASE_15M_DIR / "full_ticks"
OB_15M_DIR   = BASE_15M_DIR / "order_books"
SUMMARY_15M  = BASE_15M_DIR / "market_summaries.json"

BASE_1H_DIR  = Path("logs/btc_1h_logs")
FULL_1H_DIR  = BASE_1H_DIR / "full_ticks"
OB_1H_DIR    = BASE_1H_DIR / "order_books"
SUMMARY_1H   = BASE_1H_DIR / "market_summaries.json"

BINANCE_TICKS_DIR   = Path("logs/btc_5m_logs/Binance_5m_btcusd_ticks")
BINANCE_OB_DIR      = Path("logs/btc_5m_logs/Binance_5m_btcusd_ob")

BROADCAST_PORT      = 65432
GAMMA_API_URL       = "https://gamma-api.polymarket.com/events"
CLOB_REST_URL       = "https://clob.polymarket.com"
CLOB_WS_URL         = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
FLUSH_EVERY_N_TICKS = 5

# L2 order book settings
BOOK_LEVELS         = 10
BOOK_BROADCAST_MS   = 100

# EST = UTC-5.  Change to timedelta(hours=-4) during EDT (summer months).
ET = timezone(timedelta(hours=-5))

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("PolyHFT")

# ---------------------------------------------------------------------------
# BROADCAST SERVER  (5m graph + order book)
# ---------------------------------------------------------------------------

class BroadcastServer:
    """
    TCP server on BROADCAST_PORT.
    Sends two message types, both newline-terminated JSON:
      {"type": "tick",  "slug": ..., "t": ms, "y": 0.55, "n": 0.45}
      {"type": "book",  "slug": ..., "t": ms,
       "yes_bids": [[p,s],...], "yes_asks": [[p,s],...],
       "no_bids":  [[p,s],...], "no_asks":  [[p,s],...]}
    """
    def __init__(self):
        self.clients: list = []
        self.lock = threading.Lock()
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("localhost", BROADCAST_PORT))
        self.server.listen(5)
        self.running = True
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        logger.info(f"📡 Broadcast Server listening on port {BROADCAST_PORT}...")
        while self.running:
            try:
                client, addr = self.server.accept()
                with self.lock:
                    self.clients.append(client)
                logger.info(f"   Client connected from {addr}")
            except Exception:
                break

    def _send(self, payload: str):
        """Send a newline-terminated JSON string to all connected clients."""
        data = (payload + "\n").encode("utf-8")
        with self.lock:
            for c in self.clients[:]:
                try:
                    c.sendall(data)
                except Exception:
                    self.clients.remove(c)
                    try:
                        c.close()
                    except Exception:
                        pass

    def send_tick(self, slug: str, rel_time: int, yes: float, no: float):
        payload = json.dumps({
            "type": "tick",
            "slug": slug,
            "t": rel_time,
            "y": yes,
            "n": no
        })
        self._send(payload)

    def send_book(self, slug: str, rel_time: int,
                  yes_bids: List, yes_asks: List,
                  no_bids:  List, no_asks:  List):
        payload = json.dumps({
            "type":     "book",
            "slug":     slug,
            "t":        rel_time,
            "yes_bids": yes_bids,
            "yes_asks": yes_asks,
            "no_bids":  no_bids,
            "no_asks":  no_asks,
        })
        self._send(payload)


broadcaster = BroadcastServer()

# ---------------------------------------------------------------------------
# DATA STRUCTURES
# ---------------------------------------------------------------------------

@dataclass
class MarketMetadata:
    market_id: str
    event_slug: str
    start_ts: int
    end_ts: int
    token_yes_id: str
    token_no_id: str
    interval_seconds: int
    full_log_dir: Path
    ob_log_dir: Path
    summary_file: Path
    broadcast: bool
    terminal_output: bool


@dataclass
class OrderBook:
    """
    Maintains a live L2 order book for one token (Yes or No).
    bids : dict  price -> size  (buyers, descending)
    asks : dict  price -> size  (sellers, ascending)
    """
    bids: Dict[float, float] = field(default_factory=dict)
    asks: Dict[float, float] = field(default_factory=dict)

    def apply_update(self, side: str, price: float, size: float):
        """
        Apply one order book delta from the WebSocket.
        side : "BUY" (bid) or "SELL" (ask)
        size = 0 means the level was removed.
        """
        book = self.bids if side == "BUY" else self.asks
        if size <= 0.0:
            book.pop(price, None)
        else:
            book[price] = size

    def top_bids(self, n: int = BOOK_LEVELS) -> List[List[float]]:
        """Return top-n bids as [[price, size], ...] sorted descending."""
        return [[p, self.bids[p]] for p in sorted(self.bids, reverse=True)[:n]]

    def top_asks(self, n: int = BOOK_LEVELS) -> List[List[float]]:
        """Return top-n asks as [[price, size], ...] sorted ascending."""
        return [[p, self.asks[p]] for p in sorted(self.asks)[:n]]

    def best_ask(self) -> Optional[float]:
        return min(self.asks) if self.asks else None

    def best_bid(self) -> Optional[float]:
        return max(self.bids) if self.bids else None

    def mid_price(self) -> Optional[float]:
        ba, bb = self.best_ask(), self.best_bid()
        if ba is not None and bb is not None:
            return (ba + bb) / 2
        return ba or bb

    def spread(self) -> Optional[float]:
        ba, bb = self.best_ask(), self.best_bid()
        if ba is not None and bb is not None:
            return round(ba - bb, 4)
        return None

    def imbalance(self) -> Optional[float]:
        """
        Order book imbalance = bid_depth / (bid_depth + ask_depth)
        Values > 0.5 mean more buying pressure.
        """
        bid_depth = sum(self.bids.values())
        ask_depth = sum(self.asks.values())
        total = bid_depth + ask_depth
        return round(bid_depth / total, 4) if total > 0 else None


# ---------------------------------------------------------------------------
# 1-HOUR SLUG HELPERS
# ---------------------------------------------------------------------------

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

_1H_SLUG_RE = re.compile(r"^bitcoin-up-or-down-([a-z]+)-(\d+)-(\d+)(am|pm)-et$")


def _ts_to_1h_slug(ts: int) -> str:
    dt    = datetime.fromtimestamp(ts, tz=ET)
    month = dt.strftime("%B").lower()
    day   = dt.day
    h     = dt.hour
    if h == 0:
        label = "12am"
    elif h < 12:
        label = f"{h}am"
    elif h == 12:
        label = "12pm"
    else:
        label = f"{h - 12}pm"
    return f"bitcoin-up-or-down-{month}-{day}-{label}-et"


def _1h_slug_to_ts(slug: str) -> Optional[int]:
    m = _1H_SLUG_RE.match(slug)
    if not m:
        return None
    month_str, day_str, hour_str, ampm = m.groups()
    month_num = _MONTHS.get(month_str)
    if not month_num:
        return None
    day     = int(day_str)
    hour_12 = int(hour_str)
    if ampm == "am":
        hour_24 = 0 if hour_12 == 12 else hour_12
    else:
        hour_24 = 12 if hour_12 == 12 else hour_12 + 12
    now_et = datetime.now(tz=ET)
    for year in (now_et.year, now_et.year + 1):
        try:
            dt_et = datetime(year, month_num, day, hour_24, 0, 0, tzinfo=ET)
            ts = int(dt_et.timestamp())
            if abs(ts - time.time()) <= 4 * 3600:
                return ts
        except ValueError:
            continue
    return None

# ---------------------------------------------------------------------------
# SLUG GENERATORS
# ---------------------------------------------------------------------------

def get_target_slugs() -> List[tuple]:
    """Returns list of (slug, interval_seconds) for current + next slots."""
    now = time.time()
    candidates = []

    # 5-minute slots (current + next 2)
    slot_5m = math.floor(now / 300) * 300
    for i in range(3):
        candidates.append((f"btc-updown-5m-{int(slot_5m + i * 300)}", 300))

    # 15-minute slots (current + next 2)
    slot_15m = math.floor(now / 900) * 900
    for i in range(3):
        candidates.append((f"btc-updown-15m-{int(slot_15m + i * 900)}", 900))

    # 1-hour slots (current + next 2) — human-readable ET slugs
    slot_1h = math.floor(now / 3600) * 3600
    for i in range(3):
        ts   = int(slot_1h + i * 3600)
        slug = _ts_to_1h_slug(ts)
        candidates.append((slug, 3600))

    return candidates

# ---------------------------------------------------------------------------
# DISK I/O
# ---------------------------------------------------------------------------

def ensure_dirs():
    for d in (FULL_5M_DIR, FULL_15M_DIR, FULL_1H_DIR, OB_5M_DIR, OB_15M_DIR, OB_1H_DIR, BINANCE_TICKS_DIR, BINANCE_OB_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for sf in (SUMMARY_5M, SUMMARY_15M, SUMMARY_1H):
        if not sf.exists():
            sf.write_text(json.dumps([]))


def flush_ticks_to_disk(market: MarketMetadata, tick_buffer: List[Dict]):
    if not tick_buffer:
        return
    path = market.full_log_dir / f"{market.event_slug}_FULL.json"
    try:
        doc = json.loads(path.read_text()) if path.exists() else {"slug": market.event_slug, "ticks": []}
        doc["ticks"].extend(tick_buffer)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        tmp.replace(path)
    except Exception as e:
        logger.error(f"Tick flush error for {market.event_slug}: {e}")


def flush_ob_to_disk(market: MarketMetadata, ob_buffer: List[Dict]):
    """Saves the separated Level 2 order book snapshot buffer to a dedicated JSON file."""
    if not ob_buffer:
        return
    path = market.ob_log_dir / f"{market.event_slug}_OB.json"
    try:
        doc = json.loads(path.read_text()) if path.exists() else {"slug": market.event_slug, "order_books": []}
        doc["order_books"].extend(ob_buffer)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        tmp.replace(path)
    except Exception as e:
        logger.error(f"Order book flush error for {market.event_slug}: {e}")


def compute_lowest_entry(market: MarketMetadata, winner: str) -> Optional[float]:
    """
    Read the full tick file for this market and return the lowest price
    recorded for the winning side across all ticks.
    """
    path = market.full_log_dir / f"{market.event_slug}_FULL.json"
    try:
        if not path.exists():
            return None
        doc       = json.loads(path.read_text())
        ticks     = doc.get("ticks", [])
        if not ticks:
            return None
        price_key = "p_yes" if winner == "Yes" else "p_no"
        prices    = [t[price_key] for t in ticks if t.get(price_key, 0) > 0.005]
        return round(min(prices), 4) if prices else None
    except Exception as e:
        logger.error(f"compute_lowest_entry error for {market.event_slug}: {e}")
        return None


def save_summary(market: MarketMetadata, winner: str, lowest_entry: float):
    """
    Append one entry to market_summaries.json.
    Only called when the final tick is >= 0.90 or API resolution received.
    """
    try:
        sf = market.summary_file
        s: List[Dict] = json.loads(sf.read_text()) if sf.exists() else []
        if any(e["slug"] == market.event_slug for e in s):
            logger.warning(f"⚠️  Duplicate summary skipped: {market.event_slug}")
            return
        s.append({
            "slug":               market.event_slug,
            "winner":             winner,
            "lowest_entry_price": lowest_entry,
        })
        sf.write_text(json.dumps(s, indent=2))
        logger.info(
            f"💾 Summary saved: {market.event_slug} | winner={winner} | "
            f"lowest_entry_price={lowest_entry}"
        )
    except Exception as e:
        logger.error(f"Summary save error for {market.event_slug}: {e}")

# ---------------------------------------------------------------------------
# API — MARKET DISCOVERY
# ---------------------------------------------------------------------------

async def find_market_metadata(
    session: aiohttp.ClientSession, slug: str, interval: int
) -> Optional[MarketMetadata]:

    if interval in (300, 900):
        try:
            start_ts = int(slug.split("-")[-1])
        except ValueError:
            return None
    else:
        start_ts = _1h_slug_to_ts(slug)
        if start_ts is None:
            return None

    if time.time() > start_ts + interval + 60:
        return None

    try:
        async with session.get(GAMMA_API_URL, params={"slug": slug}) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            if not data:
                return None
            event   = data[0] if isinstance(data, list) else data
            markets = event.get("markets", [])
            if not markets:
                return None
            m   = markets[0]
            raw = m.get("clobTokenIds", "[]")
            tokens = json.loads(raw) if isinstance(raw, str) else raw
            if len(tokens) < 2:
                return None

            is_5m  = (interval == 300)
            is_15m = (interval == 900)

            if is_5m:
                full_log_dir, ob_log_dir, summary_file = FULL_5M_DIR, OB_5M_DIR, SUMMARY_5M
            elif is_15m:
                full_log_dir, ob_log_dir, summary_file = FULL_15M_DIR, OB_15M_DIR, SUMMARY_15M
            else:
                full_log_dir, ob_log_dir, summary_file = FULL_1H_DIR, OB_1H_DIR, SUMMARY_1H

            return MarketMetadata(
                market_id=m.get("id"),
                event_slug=slug,
                start_ts=start_ts,
                end_ts=start_ts + interval,
                token_yes_id=tokens[0],
                token_no_id=tokens[1],
                interval_seconds=interval,
                full_log_dir=full_log_dir,
                ob_log_dir=ob_log_dir,
                summary_file=summary_file,
                broadcast=is_5m,
                terminal_output=is_5m,
            )
    except Exception:
        return None

# ---------------------------------------------------------------------------
# L2 ORDER BOOK FETCHER  (REST snapshot)
# ---------------------------------------------------------------------------

async def fetch_book_snapshot(
    session: aiohttp.ClientSession,
    token_id: str,
) -> Optional[Dict]:
    """
    Pull a full L2 order book snapshot from the Polymarket CLOB REST API.
    Returns {"bids": [[price, size], ...], "asks": [[price, size], ...]}
    or None on failure.
    """
    url = f"{CLOB_REST_URL}/book"
    try:
        async with session.get(url, params={"token_id": token_id}, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            bids = [[float(b["price"]), float(b["size"])] for b in data.get("bids", [])]
            asks = [[float(a["price"]), float(a["size"])] for a in data.get("asks", [])]
            return {"bids": bids, "asks": asks}
    except Exception as e:
        logger.debug(f"Book snapshot error token={token_id[:8]}: {e}")
        return None

# ---------------------------------------------------------------------------
# STREAMING  (price ticks + L2 order book deltas)
# ---------------------------------------------------------------------------

async def stream_market(market: MarketMetadata, session: aiohttp.ClientSession):
    tick_buffer: List[Dict] = []
    ob_buffer: List[Dict]   = []
    ticks_since_flush        = 0
    current_prices           = {"Yes": 0.0, "No": 0.0}

    # L2 order books — one per token
    books: Dict[str, OrderBook] = {
        market.token_yes_id: OrderBook(),
        market.token_no_id:  OrderBook(),
    }
    last_book_broadcast_ms = 0

    # Seed the order books with a REST snapshot before streaming starts
    for token_id, label in [(market.token_yes_id, "Yes"), (market.token_no_id, "No")]:
        snap = await fetch_book_snapshot(session, token_id)
        if snap:
            for p, s in snap["bids"]:
                books[token_id].apply_update("BUY", p, s)
            for p, s in snap["asks"]:
                books[token_id].apply_update("SELL", p, s)
            bid_price = books[token_id].best_bid()
            ask_price = books[token_id].best_ask()
            spread_val = books[token_id].spread()

            bid_str = f"{bid_price:.3f}" if bid_price is not None else "None"
            ask_str = f"{ask_price:.3f}" if ask_price is not None else "None"
            spread_str = f"{spread_val:.4f}" if spread_val is not None else "None"

            logger.info(
                f"📚 Book snapshot loaded: {market.event_slug} {label}  "
                f"bid={bid_str}  "
                f"ask={ask_str}  "
                f"spread={spread_str}"
            )

    sub_msg = {
        "type":       "market",
        "assets_ids": [market.token_yes_id, market.token_no_id],
        "timestamp":  int(time.time() * 1000),
    }
    market_start_ms = market.start_ts * 1000

    try:
        async with websockets.connect(CLOB_WS_URL) as ws:
            await ws.send(json.dumps(sub_msg))

            while True:
                if time.time() > market.end_ts:
                    logger.info(f"🏁 Ended naturally: {market.event_slug}")
                    break

                try:
                    msg     = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    updates = json.loads(msg)
                    if not isinstance(updates, list):
                        updates = [updates]
                    rel_time = int(time.time() * 1000 - market_start_ms)

                    for u in updates:
                        event_type = u.get("event_type", "")
                        asset      = u.get("asset_id", "")

                        # ── Price tick ──────────────────────────────────────
                        if event_type in ("price_change", "last_trade_price"):
                            price = float(u.get("price", 0))
                            if price <= 0.005:
                                continue
                            if asset == market.token_yes_id:
                                side = "Yes"
                            elif asset == market.token_no_id:
                                side = "No"
                            else:
                                continue

                            current_prices[side] = price
                            if current_prices["Yes"] <= 0.005 or current_prices["No"] <= 0.005:
                                continue

                            tick_buffer.append({
                                "t": rel_time,
                                "p_yes": current_prices["Yes"],
                                "p_no": current_prices["No"],
                                "trigger_side": side
                            })
                            ticks_since_flush += 1

                            if ticks_since_flush >= FLUSH_EVERY_N_TICKS:
                                flush_ticks_to_disk(market, tick_buffer)
                                flush_ob_to_disk(market, ob_buffer)
                                tick_buffer.clear()
                                ob_buffer.clear()
                                ticks_since_flush = 0

                            if market.terminal_output:
                                short_id = market.event_slug.split("-")[-1][-4:]
                                print(f"[{short_id}] [{rel_time}] Yes:{current_prices['Yes']:.3f} No:{current_prices['No']:.3f}")

                            if market.broadcast:
                                broadcaster.send_tick(
                                    market.event_slug, rel_time,
                                    current_prices["Yes"], current_prices["No"]
                                )

                        # ── L2 order book delta ────────────────────────────
                        elif event_type in ("book", "order_book_change", "book_update"):
                            if asset not in books:
                                continue

                            for b in u.get("bids", []):
                                books[asset].apply_update("BUY", float(b["price"]), float(b["size"]))
                            for a in u.get("asks", []):
                                books[asset].apply_update("SELL", float(a["price"]), float(a["size"]))

                            # Throttled broadcast and logging of combined book snapshot
                            if (rel_time - last_book_broadcast_ms) >= BOOK_BROADCAST_MS:
                                yes_book = books[market.token_yes_id]
                                no_book  = books[market.token_no_id]

                                yes_bids = yes_book.top_bids()
                                yes_asks = yes_book.top_asks()
                                no_bids  = no_book.top_bids()
                                no_asks  = no_book.top_asks()

                                if market.broadcast:
                                    broadcaster.send_book(
                                        slug     = market.event_slug,
                                        rel_time = rel_time,
                                        yes_bids = yes_bids,
                                        yes_asks = yes_asks,
                                        no_bids  = no_bids,
                                        no_asks  = no_asks,
                                    )

                                ob_buffer.append({
                                    "t": rel_time,
                                    "yes_bids": yes_bids,
                                    "yes_asks": yes_asks,
                                    "no_bids": no_bids,
                                    "no_asks": no_asks
                                })

                                last_book_broadcast_ms = rel_time

                except asyncio.TimeoutError:
                    if tick_buffer or ob_buffer:
                        flush_ticks_to_disk(market, tick_buffer)
                        flush_ob_to_disk(market, ob_buffer)
                        tick_buffer.clear()
                        ob_buffer.clear()
                        ticks_since_flush = 0
                    await ws.ping()

    except Exception as e:
        logger.error(f"Stream error {market.event_slug}: {e}")

    finally:
        if tick_buffer:
            flush_ticks_to_disk(market, tick_buffer)
            tick_buffer.clear()
        if ob_buffer:
            flush_ob_to_disk(market, ob_buffer)
            ob_buffer.clear()

        await finalize_market(market, current_prices, session)

# ---------------------------------------------------------------------------
# FINALIZATION
# ---------------------------------------------------------------------------

async def finalize_market(
    market: MarketMetadata,
    current_prices: Dict,
    session: aiohttp.ClientSession,
):
    """
    Summary decision — based SOLELY on the very last tick received:

      * final YES >= 0.90  ->  compute lowest YES entry from tick file -> write summary
      * final NO  >= 0.90  ->  compute lowest NO  entry from tick file -> write summary
      * neither  >= 0.90   ->  do NOT write; poll API for official resolution
    """
    yes_final = current_prices.get("Yes", 0.0)
    no_final  = current_prices.get("No",  0.0)

    if yes_final >= 0.90:
        lowest = compute_lowest_entry(market, "Yes")
        if lowest is None:
            lowest = round(yes_final, 4)
            logger.warning(f"⚠️  Could not read tick file for lowest entry; falling back to final price.")
        logger.info(f"✅ Final YES={yes_final:.4f} >= 0.90 -> Yes | lowest_entry={lowest} | {market.event_slug}")
        save_summary(market, "Yes", lowest)

    elif no_final >= 0.90:
        lowest = compute_lowest_entry(market, "No")
        if lowest is None:
            lowest = round(no_final, 4)
            logger.warning(f"⚠️  Could not read tick file for lowest entry; falling back to final price.")
        logger.info(f"✅ Final NO={no_final:.4f} >= 0.90 -> No | lowest_entry={lowest} | {market.event_slug}")
        save_summary(market, "No", lowest)

    else:
        logger.info(
            f"⏳ Final YES={yes_final:.4f} NO={no_final:.4f} — neither >= 0.90. "
            f"Awaiting official Polymarket resolution: {market.event_slug}"
        )
        asyncio.create_task(resolve_via_api(market, session))


async def resolve_via_api(market: MarketMetadata, session: aiohttp.ClientSession):
    """Poll Polymarket until official resolution is posted, then write summary."""
    resolved, winner = False, "Unknown"

    while not resolved:
        try:
            async with session.get(GAMMA_API_URL, params={"slug": market.event_slug}) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data:
                        event   = data[0] if isinstance(data, list) else data
                        markets = event.get("markets", [])
                        if markets:
                            mkt = markets[0]
                            if mkt.get("isResolved"):
                                res = mkt.get("resolution", "")
                                if res:
                                    winner   = "Yes" if "yes" in res.lower() else "No"
                                    resolved = True
                                    logger.info(
                                        f"🏛️  Official resolution: {market.event_slug} -> {winner}"
                                    )
        except Exception as e:
            logger.warning(f"API poll error for {market.event_slug}: {e}")

        if not resolved:
            await asyncio.sleep(30)

    lowest = compute_lowest_entry(market, winner)
    if lowest is None:
        lowest = 0.0
        logger.warning(
            f"⚠️  No tick data found for {market.event_slug}; lowest_entry_price set to 0.0"
        )
    save_summary(market, winner, lowest)

# ---------------------------------------------------------------------------
# LIFECYCLE  (wait for market start -> stream)
# ---------------------------------------------------------------------------

async def lifecycle(
    market: MarketMetadata, session: aiohttp.ClientSession, active: Set[str]
):
    target = market.start_ts - 10
    while True:
        wait = target - time.time()
        if wait <= 0:
            break
        await asyncio.sleep(min(wait, 5))

    logger.info(f"🚀 Stream started: {market.event_slug}")
    await stream_market(market, session)
    active.discard(market.event_slug)

# ---------------------------------------------------------------------------
# BINANCE WEBSOCKET
# ---------------------------------------------------------------------------

def flush_binance_buffers(start_sec: int, ticks: List[Dict], obs: List[Dict]):
    if not ticks and not obs:
        return

    slug = f"btc-updown-5m-{start_sec}"

    if ticks:
        tick_path = BINANCE_TICKS_DIR / f"{slug}.json"
        try:
            doc = json.loads(tick_path.read_text()) if tick_path.exists() else {"slug": slug, "ticks": []}
            doc["ticks"].extend(ticks)
            tmp = tick_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc))
            tmp.replace(tick_path)
        except Exception as e:
            logger.error(f"Binance tick flush error: {e}")

    if obs:
        ob_path = BINANCE_OB_DIR / f"{slug}_OB.json"
        try:
            doc = json.loads(ob_path.read_text()) if ob_path.exists() else {"slug": slug, "order_books": []}
            doc["order_books"].extend(obs)
            tmp = ob_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc))
            tmp.replace(ob_path)
        except Exception as e:
            logger.error(f"Binance OB flush error: {e}")

async def stream_binance():
    url = "wss://stream.binance.com:9443/stream?streams=btcusdt@aggTrade/btcusdt@depth10@100ms"

    tick_buffer = []
    ob_buffer = []

    last_flush_time = time.time()
    current_slug_sec = 0

    while True:
        try:
            async with websockets.connect(url) as ws:
                logger.info("📈 Connected to Binance WebSocket")
                while True:
                    msg = await ws.recv()
                    payload = json.loads(msg)
                    stream = payload.get("stream")
                    data = payload.get("data")

                    if not data:
                        continue

                    now_ms = int(time.time() * 1000)
                    now_sec = now_ms // 1000
                    start_sec = (now_sec // 300) * 300
                    start_ms = start_sec * 1000

                    if current_slug_sec != 0 and start_sec != current_slug_sec:
                        flush_binance_buffers(current_slug_sec, tick_buffer, ob_buffer)
                        tick_buffer.clear()
                        ob_buffer.clear()
                        current_slug_sec = start_sec
                    elif current_slug_sec == 0:
                        current_slug_sec = start_sec

                    if stream == "btcusdt@aggTrade":
                        rel_time = data['T'] - start_ms
                        tick = {
                            "t": rel_time,
                            "price": float(data['p']),
                            "volume": float(data['q']),
                            "is_sell": data['m']
                        }
                        tick_buffer.append(tick)
                    elif stream == "btcusdt@depth10@100ms":
                        rel_time = now_ms - start_ms
                        ob = {
                            "t": rel_time,
                            "bids": [[float(p), float(q)] for p, q in data['bids']],
                            "asks": [[float(p), float(q)] for p, q in data['asks']]
                        }
                        ob_buffer.append(ob)

                    if time.time() - last_flush_time > 5:
                        flush_binance_buffers(current_slug_sec, tick_buffer, ob_buffer)
                        tick_buffer.clear()
                        ob_buffer.clear()
                        last_flush_time = time.time()

        except Exception as e:
            logger.error(f"Binance WS error: {e}")
            await asyncio.sleep(5)

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

async def run():
    ensure_dirs()
    active: Set[str] = set()

    async with aiohttp.ClientSession() as session:
        logger.info("🚀 --- ZERO-LAG MONITOR STARTED (5m + 15m + 1h + L2 books + Binance Streams) ---")
        asyncio.create_task(stream_binance())
        while True:
            for slug, interval in get_target_slugs():
                if slug not in active:
                    market = await find_market_metadata(session, slug, interval)
                    if market:
                        active.add(slug)
                        asyncio.create_task(lifecycle(market, session, active))
            await asyncio.sleep(10)


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass