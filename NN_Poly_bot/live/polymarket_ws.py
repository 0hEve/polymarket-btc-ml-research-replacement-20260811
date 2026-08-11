"""
WebSocket client for real-time Polymarket order book streaming.

Architecture mirrors logger.py exactly:
  - Dict-based incremental L2 order books (bids/asks: price -> size)
  - Books seeded from REST /book snapshot before WS streaming starts
  - Subscription: {"type": "market", "assets_ids": [...], "timestamp": ms}
  - Ticks emitted ONLY on price_change / last_trade_price events (actual trades)
  - OB deltas (book / order_book_change / book_update) update the dict-based book
  - Single recv loop with asyncio.wait_for(timeout=2.0) + ping on idle
    (mirrors logger.py stream_market — no busy-poll, no FIRST_EXCEPTION reconnect)

This ensures the feature distribution seen live matches training data exactly,
because logger.py also only generates ticks on trade events (not OB updates).

Public API:
  ws = PolymarketWSClient(ws_url, rest_base_url, timeout)
  ws.start()
  ws.subscribe_market(token_yes, token_no)   # thread-safe
  tick = ws.pop_tick()                        # Optional[MarketTick], non-blocking
  ws.stop()
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from queue import Queue, Empty

import httpx
import websockets.client

BOOK_LEVELS = 10

# Seconds of WS silence before sending a ping (mirrors logger.py timeout=2.0)
_RECV_TIMEOUT = 2.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class OrderBook:
    """
    Dict-based incremental L2 order book for one token — mirrors logger.py exactly.
    bids: price -> size  (buyers, best = highest price)
    asks: price -> size  (sellers, best = lowest price)
    """
    bids: Dict[float, float] = field(default_factory=dict)
    asks: Dict[float, float] = field(default_factory=dict)

    def apply_update(self, side: str, price: float, size: float) -> None:
        """Apply one OB delta. side='BUY' for bids, 'SELL' for asks. size=0 removes."""
        book = self.bids if side == "BUY" else self.asks
        if size <= 0.0:
            book.pop(price, None)
        else:
            book[price] = size

    def top_bids(self, n: int = BOOK_LEVELS) -> List[List[float]]:
        """[[price, size], ...] descending by price."""
        return [[p, self.bids[p]] for p in sorted(self.bids, reverse=True)[:n]]

    def top_asks(self, n: int = BOOK_LEVELS) -> List[List[float]]:
        """[[price, size], ...] ascending by price."""
        return [[p, self.asks[p]] for p in sorted(self.asks)[:n]]

    @property
    def best_bid(self) -> Optional[float]:
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return min(self.asks) if self.asks else None


@dataclass
class MarketTick:
    """
    Trade-triggered tick — emitted when a price_change or last_trade_price
    event arrives for either the YES or NO token, and both sides have valid prices.

    Mirrors the tick data in logger.py full_ticks files:
      yes_price / no_price  — actual trade price from the WS event
      yes_bids / yes_asks   — live L2 snapshot at tick time
      no_bids  / no_asks    — live L2 snapshot at tick time
    """
    yes_price: float
    no_price: float
    yes_bids: List[List[float]]   # [[price, size], ...] descending
    yes_asks: List[List[float]]   # [[price, size], ...] ascending
    no_bids: List[List[float]]
    no_asks: List[List[float]]
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# WebSocket client
# ---------------------------------------------------------------------------

class PolymarketWSClient:
    """
    Non-blocking WebSocket client. Runs a background asyncio thread.

    Architecture mirrors logger.py stream_market() exactly:
      - REST snapshot seeds both books before subscribing
      - Subscription uses {"type": "market", ...} channel
      - Single recv loop: asyncio.wait_for(ws.recv(), timeout=2.0)
        → on TimeoutError: flush any pending data and send ws.ping()
        → on real error: log and reconnect with 2s back-off
      - Subscription requests from the main thread are drained inline
        via _subscribe_queue.get_nowait() on each recv iteration
      - Only trade events (price_change / last_trade_price) produce MarketTicks
      - OB deltas (book / order_book_change / book_update) update dict-based books
    """

    WS_URL_DEFAULT = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

    def __init__(
        self,
        ws_url: str = WS_URL_DEFAULT,
        rest_base_url: str = "https://clob.polymarket.com",
        gamma_base_url: str = "https://gamma-api.polymarket.com",
        timeout: float = 8.0,
    ):
        self.ws_url = ws_url
        self.rest_base_url = rest_base_url.rstrip("/")
        self.gamma_base_url = gamma_base_url.rstrip("/")
        self.timeout = timeout

        # Async loop / thread
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # Per-token dict-based L2 books: token_id -> OrderBook
        self._books: Dict[str, OrderBook] = {}
        # Latest trade prices: token_id -> float
        self._prices: Dict[str, float] = {}

        # Active market tokens
        self._token_yes: Optional[str] = None
        self._token_no: Optional[str] = None

        # Trade-triggered tick queue (main thread reads via pop_tick / drain_ticks)
        self._tick_queue: Queue = Queue()

        # Subscription requests from main thread: (token_yes, token_no)
        # Using a threading.Queue for thread-safe puts from main thread.
        # The async loop drains it inline with get_nowait().
        self._subscribe_queue: Queue = Queue()

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background WebSocket thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._run_event_loop, daemon=True, name="PolymarketWS"
        )
        self._thread.start()
        time.sleep(0.3)

    def stop(self) -> None:
        """Stop the WebSocket and background thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)

    def _run_event_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._ws_loop())
        finally:
            self._loop.close()

    # ── REST snapshot seeding (async, mirrors logger.py fetch_book_snapshot) ──

    async def _fetch_snapshot(self, token_id: str) -> Optional[dict]:
        url = f"{self.rest_base_url}/book"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url, params={"token_id": token_id})
                if resp.status_code != 200:
                    return None
                data = resp.json()
                bids = [[float(b["price"]), float(b["size"])] for b in data.get("bids", [])]
                asks = [[float(a["price"]), float(a["size"])] for a in data.get("asks", [])]
                return {"bids": bids, "asks": asks}
        except Exception as exc:
            print(f"[WS] Snapshot fetch error {token_id[:8]}...: {exc}")
            return None

    async def _seed_books(self, token_yes: str, token_no: str) -> None:
        """Seed both books from REST before subscribing — matches logger.py exactly."""
        for token_id, label in [(token_yes, "YES"), (token_no, "NO")]:
            book = self._books.setdefault(token_id, OrderBook())
            # Clear any stale data from previous market
            book.bids.clear()
            book.asks.clear()
            snap = await self._fetch_snapshot(token_id)
            if snap:
                for p, s in snap["bids"]:
                    book.apply_update("BUY", p, s)
                for p, s in snap["asks"]:
                    book.apply_update("SELL", p, s)
                bb = book.best_bid
                ba = book.best_ask
                bb_str = f"{bb:.3f}" if bb is not None else "none"
                ba_str = f"{ba:.3f}" if ba is not None else "none"
                print(f"[WS] Seeded {label} {token_id[:8]}... bid={bb_str} ask={ba_str}")
                # Pre-seed price from mid-point so the first price_change on
                # either side immediately emits a tick instead of waiting for both.
                if bb is not None and ba is not None:
                    self._prices[token_id] = (bb + ba) / 2.0
                elif bb is not None:
                    self._prices[token_id] = bb
                elif ba is not None:
                    self._prices[token_id] = ba
            else:
                print(f"[WS] Snapshot failed for {label} — starting empty book")

    # ── Send subscription message ──────────────────────────────────────────

    @staticmethod
    async def _send_subscribe(ws, token_yes: str, token_no: str) -> None:
        """Send market-channel subscription — mirrors logger.py format exactly."""
        msg = json.dumps({
            "type":       "market",
            "assets_ids": [token_yes, token_no],
            "timestamp":  int(time.time() * 1000),
        })
        await ws.send(msg)
        print(f"[WS] Subscribed YES={token_yes[:8]}... NO={token_no[:8]}...")

    # ── WebSocket main loop ────────────────────────────────────────────────

    async def _ws_loop(self) -> None:
        """
        Outer reconnect loop — mirrors logger.py run() pattern.

        On each iteration we open one persistent WS connection and run the
        inner recv loop until it exits (error or intentional stop).  We
        reconnect after a 2s back-off, exactly like logger.py.
        """
        while self._running:
            try:
                async with websockets.client.connect(
                    self.ws_url,
                    ping_interval=None,   # we handle pings manually (mirrors logger.py)
                    ping_timeout=None,
                    close_timeout=5,
                ) as ws:
                    print(f"[WS] Connected to {self.ws_url}")

                    # Re-seed and re-subscribe on (re)connect if tokens are known
                    if self._token_yes and self._token_no:
                        await self._seed_books(self._token_yes, self._token_no)
                        await self._send_subscribe(ws, self._token_yes, self._token_no)

                    # Run the inner recv loop until an error or stop signal
                    await self._recv_loop(ws)

            except Exception as exc:
                if self._running:
                    print(f"[WS] Connection error: {exc}. Reconnecting in 2s...")
                    await asyncio.sleep(2.0)

    async def _recv_loop(self, ws) -> None:
        """
        Inner receive loop — mirrors logger.py stream_market() exactly.

        Uses asyncio.wait_for(ws.recv(), timeout=_RECV_TIMEOUT):
          - On message: parse and dispatch (price tick or OB delta)
          - On TimeoutError: send ping (keep-alive, mirrors logger.py)
          - Also drains _subscribe_queue on each iteration (zero-latency subscriptions)
        """
        while self._running:
            # ── Drain any pending subscription requests (non-blocking) ─────
            try:
                while True:
                    token_yes, token_no = self._subscribe_queue.get_nowait()
                    # Clear old prices so new seeds always win
                    self._prices.pop(self._token_yes, None)
                    self._prices.pop(self._token_no, None)
                    await self._seed_books(token_yes, token_no)
                    self._token_yes = token_yes
                    self._token_no  = token_no
                    # Drain stale ticks from the previous market
                    while not self._tick_queue.empty():
                        try:
                            self._tick_queue.get_nowait()
                        except Empty:
                            break
                    await self._send_subscribe(ws, token_yes, token_no)
            except Empty:
                pass

            # ── Receive next message (with timeout → ping on idle) ─────────
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=_RECV_TIMEOUT)
            except asyncio.TimeoutError:
                # No message in _RECV_TIMEOUT seconds — send a ping (mirrors logger.py)
                try:
                    await ws.ping()
                except Exception:
                    return  # connection dead — exit to trigger reconnect
                continue
            except Exception:
                # Real WS error — exit inner loop so outer loop reconnects
                return

            # ── Parse and dispatch ────────────────────────────────────────
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict):
                    payload = [payload]
                for event in payload:
                    self._handle_event(event)
            except json.JSONDecodeError:
                pass
            except Exception as exc:
                print(f"[WS] Parse error: {exc}")

    # ── Event dispatcher ──────────────────────────────────────────────────

    def _handle_event(self, event: dict) -> None:
        etype = event.get("event_type", "")
        asset_id = event.get("asset_id", "")

        if not asset_id:
            return

        # ── Trade tick (price_change or last_trade_price) ──────────────────
        # Mirrors logger.py: emits a MarketTick only when BOTH sides have prices
        if etype in ("price_change", "last_trade_price"):
            if asset_id != self._token_yes and asset_id != self._token_no:
                return
            try:
                price = float(event.get("price", 0))
            except (ValueError, TypeError):
                return
            if price <= 0.005:
                return

            self._prices[asset_id] = price

            yes_price = self._prices.get(self._token_yes, 0.0)
            no_price  = self._prices.get(self._token_no,  0.0)
            if yes_price <= 0.005 or no_price <= 0.005:
                return  # wait until both sides are initialised

            yes_book = self._books.get(self._token_yes, OrderBook())
            no_book  = self._books.get(self._token_no,  OrderBook())

            tick = MarketTick(
                yes_price=yes_price,
                no_price=no_price,
                yes_bids=yes_book.top_bids(),
                yes_asks=yes_book.top_asks(),
                no_bids=no_book.top_bids(),
                no_asks=no_book.top_asks(),
            )
            self._tick_queue.put(tick)

        # ── OB delta (book / order_book_change / book_update) ─────────────
        # Mirrors logger.py: update dict-based book via apply_update()
        elif etype in ("book", "order_book_change", "book_update"):
            if asset_id != self._token_yes and asset_id != self._token_no:
                return
            book = self._books.get(asset_id)
            if book is None:
                book = OrderBook()
                self._books[asset_id] = book
            for b in event.get("bids", []):
                try:
                    if isinstance(b, dict):
                        book.apply_update("BUY", float(b["price"]), float(b["size"]))
                    else:
                        book.apply_update("BUY", float(b[0]), float(b[1]))
                except (KeyError, ValueError, TypeError, IndexError):
                    continue
            for a in event.get("asks", []):
                try:
                    if isinstance(a, dict):
                        book.apply_update("SELL", float(a["price"]), float(a["size"]))
                    else:
                        book.apply_update("SELL", float(a[0]), float(a[1]))
                except (KeyError, ValueError, TypeError, IndexError):
                    continue

    # ── Public API ─────────────────────────────────────────────────────────

    def subscribe_market(self, token_yes: str, token_no: str) -> None:
        """
        Subscribe to YES and NO tokens for a market (thread-safe).

        Seeds books from REST and sends the market-channel subscription message.
        On market transition, old prices are cleared and the tick queue is drained.
        """
        self._subscribe_queue.put((token_yes, token_no))

    def pop_tick(self) -> Optional[MarketTick]:
        """
        Return the oldest pending trade-triggered tick (non-blocking, thread-safe).
        Returns None if no new tick is available.
        """
        try:
            return self._tick_queue.get_nowait()
        except Empty:
            return None

    def drain_ticks(self, max_items: Optional[int] = None) -> List[MarketTick]:
        """
        Drain up to ``max_items`` pending ticks in FIFO order.

        This lets the live feature builder catch up when multiple trade prints
        arrive between polling iterations without changing downstream strategy
        logic.
        """
        ticks: List[MarketTick] = []
        remaining = max_items
        while remaining is None or remaining > 0:
            try:
                ticks.append(self._tick_queue.get_nowait())
            except Empty:
                break
            if remaining is not None:
                remaining -= 1
        return ticks
