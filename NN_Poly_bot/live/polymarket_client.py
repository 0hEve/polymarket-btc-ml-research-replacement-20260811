from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

import httpx
import json
import math
import time


@dataclass
class OrderBook:
    token_id: str
    bids: list
    asks: list
    last_trade_price: float | None = None

    @property
    def best_bid(self) -> float | None:
        if self.bids:
            return float(self.bids[0][0])
        # Do NOT fall back to last_trade_price.  When the book is empty (market
        # makers withdrew quotes near expiry) last_trade_price is often the
        # stale initial trade (0.50) from when the market opened, which has
        # nothing to do with the current price.  Returning None forces the
        # caller to skip the tick entirely rather than feeding a phantom 0.5.
        return None

    @property
    def best_ask(self) -> float | None:
        if self.asks:
            return float(self.asks[0][0])
        return None  # same rationale as best_bid above


class PolymarketClient:
    """
    Minimal client for Polymarket CLOB orderbook endpoints and market discovery.
    """

    def __init__(
        self,
        base_url: str = "https://clob.polymarket.com",
        gamma_base_url: str = "https://gamma-api.polymarket.com",
        timeout: float = 3.0,
    ):
        self.base_url = base_url.rstrip("/")
        # polymarket-data.com hosts docs; gamma-api.polymarket.com hosts the JSON API
        if "polymarket-data.com" in gamma_base_url:
            gamma_base_url = "https://gamma-api.polymarket.com"
        self.gamma_base_url = gamma_base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)

    def get_orderbook(self, token_id: str) -> OrderBook:
        url = f"{self.base_url}/book"
        resp = self.client.get(url, params={"token_id": token_id})
        resp.raise_for_status()
        # Be defensive: on some failures Polymarket returns non-JSON.
        try:
            data: Dict[str, Any] = resp.json()
        except Exception as exc:
            snippet = (resp.text or "")[:200]
            raise RuntimeError(f"Non-JSON /book response ({resp.status_code}): {snippet}") from exc
        bids_raw = data.get("bids", []) or []
        asks_raw = data.get("asks", []) or []

        def norm(side: list) -> list[list[float]]:
            out: list[list[float]] = []
            for lvl in side:
                if isinstance(lvl, dict):
                    p = lvl.get("price")
                    s = lvl.get("size")
                elif isinstance(lvl, (list, tuple)) and len(lvl) >= 2:
                    p, s = lvl[0], lvl[1]
                else:
                    continue
                try:
                    out.append([float(p), float(s)])
                except (TypeError, ValueError):
                    continue
            # bids should be highest first; asks lowest first (API already sorted, but enforce)
            return out

        bids = norm(bids_raw)
        asks = norm(asks_raw)
        bids.sort(key=lambda x: x[0], reverse=True)
        asks.sort(key=lambda x: x[0])

        last_trade_price = data.get("last_trade_price")
        try:
            last_trade_price = float(last_trade_price) if last_trade_price is not None else None
        except (TypeError, ValueError):
            last_trade_price = None

        return OrderBook(token_id=token_id, bids=bids, asks=asks, last_trade_price=last_trade_price)

    def discover_btc_5m_market_info(
        self,
        slug_prefix: str = "btc-updown-5m",
        interval_seconds: int = 300,
        lookahead_slots: int = 3,
    ) -> "MarketInfo":
        """
        Discover the current active btc-updown-5m market via Gamma EVENTS API using
        the same time-slot slug scheme as your `logger.py`.

        This avoids brittle global search over /markets (which may not include these
        rapidly-rotating slugs in the first N results).
        """
        url = f"{self.gamma_base_url}/events"
        now = time.time()
        slot = math.floor(now / interval_seconds) * interval_seconds

        last_err: str | None = None
        for i in range(max(1, int(lookahead_slots))):
            start_ts = int(slot + i * interval_seconds)

            # Never lock onto a market that has not started yet.  The next slot's
            # book is initialised at 0.50/0.50 and has no price history; picking
            # it up prematurely causes phantom 0.5 ticks to appear mid-market and
            # confuses the LSTM buffer.
            if start_ts > now:
                continue

            slug = f"{slug_prefix}-{start_ts}"
            try:
                resp = self.client.get(url, params={"slug": slug, "active": "true"})
                if resp.status_code != 200:
                    last_err = f"{resp.status_code}"
                    continue
                data = resp.json()
                event = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else None)
                if not event:
                    continue
                markets = event.get("markets", [])
                if not markets:
                    continue
                m = markets[0]
                raw = m.get("clobTokenIds", "[]")
                tokens = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(tokens, list) or len(tokens) < 2:
                    continue
                return MarketInfo(
                    slug=slug,
                    token_id_yes=str(tokens[0]),
                    token_id_no=str(tokens[1]),
                    end_ts=float(start_ts + interval_seconds),
                )
            except Exception as exc:
                last_err = str(exc)
                continue

        raise RuntimeError(f"No active {slug_prefix} market found via /events. Last error: {last_err}")

    def discover_btc_5m_markets(
        self,
        slug_prefix: str = "btc-updown-5m",
        interval_seconds: int = 300,
        lookahead_slots: int = 3,
    ) -> List[str]:
        info = self.discover_btc_5m_market_info(
            slug_prefix=slug_prefix, interval_seconds=interval_seconds, lookahead_slots=lookahead_slots
        )
        return [info.token_id_yes]

    def fetch_market_winner(self, slug: str) -> Optional[float]:
        """Query Gamma API for the resolved winner of a market by slug.

        Returns 1.0 if YES won, 0.0 if NO won, or None if not yet resolved / unavailable.
        Does NOT pass active=true so resolved markets are included in the response.
        """
        try:
            url = f"{self.gamma_base_url}/events"
            resp = self.client.get(url, params={"slug": slug})
            if resp.status_code != 200:
                return None
            data = resp.json()
            event = (
                data[0] if isinstance(data, list) and data
                else (data if isinstance(data, dict) else None)
            )
            if not event:
                return None
            markets = event.get("markets", [])
            if not markets:
                return None
            winner = str(markets[0].get("winner", "")).strip().lower()
            if winner == "yes":
                return 1.0
            if winner == "no":
                return 0.0
            return None
        except Exception:
            return None

    def close(self) -> None:
        self.client.close()

@dataclass
class MarketInfo:
    slug: str
    token_id_yes: str
    token_id_no: str
    end_ts: Optional[float]  # epoch seconds

def _parse_iso_ts(s: str | None) -> Optional[float]:
    if not s:
        return None
    try:
        # gamma-api uses Z; datetime.fromisoformat doesn't like it
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).astimezone(timezone.utc).timestamp()
    except Exception:
        return None

def _parse_json_list(x: Any) -> list:
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            v = json.loads(x)
            return v if isinstance(v, list) else []
        except Exception:
            return []
    return []

def _choose_yes_token(m: Dict[str, Any]) -> Optional[str]:
    outcomes = _parse_json_list(m.get("outcomes")) or _parse_json_list(m.get("outcomeNames"))
    token_ids = _parse_json_list(m.get("clobTokenIds")) or _parse_json_list(m.get("clob_token_ids"))
    if not token_ids:
        return None
    if outcomes and len(outcomes) == len(token_ids):
        for idx, name in enumerate(outcomes):
            n = str(name).lower()
            if ("yes" in n) or ("up" in n):
                return str(token_ids[idx])
    # fallback: first token corresponds to first outcome
    return str(token_ids[0])
