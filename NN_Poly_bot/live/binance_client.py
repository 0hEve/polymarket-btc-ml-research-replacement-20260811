from __future__ import annotations

import time
from typing import Optional

import requests


class BinanceClient:
    """
    Thin client for Binance public REST API (no API key required).
    Used to fetch BTC/USDT trade ticks for tri-modal time-grid features.
    """

    BASE_URL = "https://api.binance.com"

    def __init__(self, symbol: str = "BTCUSDT", timeout: float = 5.0):
        self.symbol = symbol
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})

    def get_recent_trades(self, symbol: Optional[str] = None, limit: int = 1000) -> list[dict]:
        """
        GET /api/v3/trades - returns up to 1000 most recent trades.

        Returns list of:
          {"id": int, "price": float, "volume": float,
           "time": int (Unix ms), "is_sell": bool}
        """
        sym = symbol or self.symbol
        url = f"{self.BASE_URL}/api/v3/trades"
        resp = self._session.get(
            url,
            params={"symbol": sym, "limit": min(limit, 1000)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        raw = resp.json()
        return [
            {
                "id": int(t["id"]),
                "price": float(t["price"]),
                "volume": float(t["qty"]),
                "time": int(t["time"]),
                "is_sell": bool(t.get("isBuyerMaker", False)),
            }
            for t in raw
        ]

    @staticmethod
    def _normalize_agg_trade(trade: dict) -> dict:
        return {
            "id": int(trade["a"]),   # aggTradeId
            "price": float(trade["p"]),
            "volume": float(trade["q"]),
            "time": int(trade["T"]),  # Unix ms
            "is_sell": bool(trade["m"]),
        }

    def get_trades_since(
        self,
        since_ms: int,
        symbol: Optional[str] = None,
        last_trade_id: Optional[int] = None,
        max_batches: int = 20,
    ) -> list[dict]:
        """
        Fetch aggTrades since `since_ms`, resuming by aggTrade id when possible.

        A pure time-window query can miss trades when more than 1000 aggTrades
        share the same millisecond range. Once we know the last processed
        aggTrade id, continue with `fromId` pagination to avoid those gaps.

        Returns list of:
          {"id": int, "price": float, "volume": float,
           "time": int (Unix ms), "is_sell": bool}
        """
        sym = symbol or self.symbol
        url = f"{self.BASE_URL}/api/v3/aggTrades"
        now_ms = int(time.time() * 1000)
        all_trades: list[dict] = []
        seen_ids: set[int] = set()
        max_batches = max(1, int(max_batches))
        batches = 0

        def _fetch(params: dict) -> list[dict]:
            resp = self._session.get(url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            raw = resp.json()
            if not isinstance(raw, list):
                print(f"[Binance] unexpected response (not a list): {str(raw)[:300]}")
                return []
            return raw

        next_from_id = (int(last_trade_id) + 1) if last_trade_id is not None else None

        if next_from_id is None:
            try:
                batch = _fetch({
                    "symbol": sym,
                    "startTime": since_ms,
                    "limit": 1000,
                })
            except Exception as exc:
                print(f"[Binance] startTime fetch error: {exc}")
                return []
            batches += 1

            for raw_trade in batch:
                trade = self._normalize_agg_trade(raw_trade)
                if trade["time"] > now_ms or trade["time"] < since_ms or trade["id"] in seen_ids:
                    continue
                all_trades.append(trade)
                seen_ids.add(trade["id"])

            if batch and len(batch) >= 1000:
                next_from_id = int(batch[-1]["a"]) + 1

        while next_from_id is not None and batches < max_batches:
            try:
                batch = _fetch({
                    "symbol": sym,
                    "fromId": next_from_id,
                    "limit": 1000,
                })
            except Exception as exc:
                print(f"[Binance] fromId fetch error: {exc}")
                break
            batches += 1

            if not batch:
                break

            reached_now = False
            last_id = next_from_id - 1
            for raw_trade in batch:
                trade = self._normalize_agg_trade(raw_trade)
                last_id = trade["id"]
                if trade["time"] > now_ms:
                    reached_now = True
                    break
                if trade["time"] < since_ms or trade["id"] in seen_ids:
                    continue
                all_trades.append(trade)
                seen_ids.add(trade["id"])

            if reached_now or len(batch) < 1000:
                break

            next_from_id = last_id + 1

        all_trades.sort(key=lambda trade: (trade["time"], trade["id"]))
        return all_trades
