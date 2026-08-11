"""
DashboardStateWriter — writes bot runtime state to dashboard/state/ for PolyView.

Each running bot instance gets a unique bot_id (e.g. "paper-a1b2", "live-c3d4").
State is written as JSON (throttled to 1/s) and history is appended to JSONL.
"""
from __future__ import annotations

import json
import os
import random
import string
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


def _slug_to_title(slug: str) -> str:
    """Convert a market slug to a human-readable title.

    5m slug:  btc-updown-5m-1772818200 -> '12:00-12:05 UTC'
    1h slug:  bitcoin-up-or-down-march-24-2026-8pm-et -> 'Mar 24 8pm ET'
              bitcoin-up-or-down-march-24-8pm-et -> 'Mar 24 8pm ET'
    """
    # 5m numeric timestamp slug
    try:
        ts = int(slug.split("-")[-1])
        start = datetime.utcfromtimestamp(ts)
        end = start + timedelta(minutes=5)
        return f"{start:%H:%M}-{end:%H:%M} UTC"
    except (ValueError, OSError):
        pass

    # 1h slug: bitcoin-up-or-down-{month}-{day}-[{year}-]{hour}{am/pm}-et
    try:
        parts = slug.split("-")
        # Find the am/pm token index
        ampm_idx = next(
            (i for i, p in enumerate(parts) if p in ("am", "pm")),
            None,
        )
        if ampm_idx is not None:
            hour_tok = parts[ampm_idx - 1]  # e.g. "8"
            ampm     = parts[ampm_idx]      # "am" / "pm"
            # Walk backward from ampm_idx to find day and month
            # Format: ...{month}-{day}-[{year}-]{hour}{am/pm}-et
            # ampm_idx-1 is hour, try ampm_idx-2 as year (4 digits) or day
            if ampm_idx >= 4:
                maybe_year = parts[ampm_idx - 2]
                if len(maybe_year) == 4 and maybe_year.isdigit():
                    day   = parts[ampm_idx - 3]
                    month = parts[ampm_idx - 4]
                else:
                    day   = parts[ampm_idx - 2]
                    month = parts[ampm_idx - 3]
            else:
                day   = parts[ampm_idx - 2] if ampm_idx >= 3 else "?"
                month = parts[ampm_idx - 3] if ampm_idx >= 4 else "?"
            mon_abbr = month[:3].capitalize()
            return f"{mon_abbr} {day} {hour_tok}{ampm} ET"
    except Exception:
        pass

    return slug


class DashboardStateWriter:
    """
    Writes bot state to dashboard/state/{bot_id}.json and history JSONL.

    Thread-safe for single-writer use (one bot instance per writer).
    """

    def __init__(
        self,
        state_dir: Path,
        mode: str,
        label: str,
        starting_balance: float,
        write_interval_seconds: float = 1.0,
        history_retention_days: int = 7,
        stable_id: Optional[str] = None,
    ) -> None:
        if stable_id:
            self.bot_id = stable_id
        else:
            hex_suffix = "".join(random.choices(string.hexdigits[:16], k=4)).lower()
            self.bot_id = f"{mode}-{hex_suffix}"
        self.mode = mode
        self.label = label
        self.starting_balance = starting_balance
        self.write_interval = write_interval_seconds
        self.retention_days = history_retention_days

        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self._state_file = self.state_dir / f"{self.bot_id}.json"
        self._history_file = self.state_dir / f"{self.bot_id}_history.jsonl"
        self._trades_file = self.state_dir / f"{self.bot_id}_trades.jsonl"

        self._started_at = time.time()
        self._last_write = 0.0
        self._last_balance: Optional[float] = None

    def update(
        self,
        balance: float,
        peak_balance: float,
        current_market: Optional[Dict[str, Any]],
        session_stats: Dict[str, Any],
        model_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Write state file (throttled) and append history on balance change."""
        now = time.time()

        # Append to history on balance change
        if self._last_balance is None or abs(balance - self._last_balance) > 0.001:
            self._append_history(now, balance)
            self._last_balance = balance

        # Throttle full state writes to write_interval
        if now - self._last_write < self.write_interval:
            return

        dd_pct = 0.0
        if peak_balance > 0:
            dd_pct = round((balance - peak_balance) / peak_balance * 100, 2)

        state: Dict[str, Any] = {
            "bot_id": self.bot_id,
            "mode": self.mode,
            "label": self.label,
            "started_at": self._started_at,
            "last_updated": now,
            "balance": round(balance, 4),
            "peak_balance": round(peak_balance, 4),
            "starting_balance": round(self.starting_balance, 4),
            "current_drawdown_pct": dd_pct,
            "current_market": current_market,
            "session_stats": session_stats,
            "model_info": model_info,
        }

        try:
            tmp = self._state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            tmp.replace(self._state_file)
        except Exception as exc:
            print(f"[state_writer] Write error: {exc}")

        self._last_write = now

    def _append_history(self, ts: float, balance: float) -> None:
        """Append one balance record to the JSONL history file, pruning old records."""
        record = json.dumps({"ts": round(ts, 3), "balance": round(balance, 4)})
        cutoff = ts - self.retention_days * 86400

        try:
            # Read existing lines and filter to retention window
            existing: List[str] = []
            if self._history_file.exists():
                for line in self._history_file.read_text("utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if obj.get("ts", 0) >= cutoff:
                            existing.append(line)
                    except Exception:
                        continue

            existing.append(record)
            self._history_file.write_text(
                "\n".join(existing) + "\n", encoding="utf-8"
            )
        except Exception as exc:
            print(f"[state_writer] History append error: {exc}")

    def log_trade(self, trade: Dict[str, Any]) -> None:
        """Append one closed-trade record to {bot_id}_trades.jsonl."""
        try:
            line = json.dumps(trade) + "\n"
            with open(self._trades_file, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception as exc:
            print(f"[state_writer] Trade log error: {exc}")

    def cleanup(self) -> None:
        """Remove state file on shutdown so dashboard shows bot as offline."""
        try:
            if self._state_file.exists():
                self._state_file.unlink()
        except Exception:
            pass

    def build_market_state(
        self,
        slug: str,
        end_ts: Optional[float],
        yes_price: float,
        btc_price: Optional[float],
        btc_entry_price: Optional[float],
        position_history: List[Dict],
        btc_history: List[Dict],
        open_positions: List[Dict],
    ) -> Dict[str, Any]:
        """Helper to build the current_market dict for update()."""
        return {
            "slug": slug,
            "title": _slug_to_title(slug),
            "end_ts": end_ts,
            "yes_price": round(yes_price, 4),
            "btc_price": round(btc_price, 2) if btc_price is not None else None,
            "btc_entry_price": round(btc_entry_price, 2) if btc_entry_price is not None else None,
            "position_history": position_history,
            "btc_history": btc_history,
            "open_positions": open_positions,
        }
