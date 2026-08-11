"""
Scans the dashboard/state/ directory to build the list of active bots
and load their balance history.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


# Bot is considered offline if last_updated is older than this
_OFFLINE_THRESHOLD_SECONDS = 30.0


def scan_active_bots(state_dir: Path) -> List[Dict[str, Any]]:
    """Read all *{bot_id}.json state files and return list of bot states.

    Bots whose last_updated is >30s ago are included but marked offline
    via an injected 'online' field set to False.
    """
    bots: List[Dict[str, Any]] = []
    state_dir = Path(state_dir)
    if not state_dir.exists():
        return bots

    now = time.time()
    for path in sorted(state_dir.glob("*.json")):
        if path.name.endswith("_history.jsonl") or path.name == ".gitkeep":
            continue
        try:
            state = json.loads(path.read_text("utf-8"))
            last_updated = float(state.get("last_updated", 0))
            state["online"] = (now - last_updated) < _OFFLINE_THRESHOLD_SECONDS
            bots.append(state)
        except Exception:
            continue

    return bots


def load_history(state_dir: Path, bot_id: str) -> List[Dict[str, Any]]:
    """Load balance history from {bot_id}_history.jsonl.

    Returns a list of {"ts": float, "balance": float} dicts sorted by ts.
    """
    history_file = Path(state_dir) / f"{bot_id}_history.jsonl"
    if not history_file.exists():
        return []

    records: List[Dict[str, Any]] = []
    cutoff = time.time() - 7 * 86400  # 7-day window

    try:
        for line in history_file.read_text("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("ts", 0) >= cutoff:
                    records.append(obj)
            except Exception:
                continue
    except Exception:
        return []

    return sorted(records, key=lambda r: r["ts"])


def load_trades(state_dir: Path, bot_id: str, max_records: int = 500) -> List[Dict[str, Any]]:
    """Load the last max_records closed trades from {bot_id}_trades.jsonl."""
    trades_file = Path(state_dir) / f"{bot_id}_trades.jsonl"
    if not trades_file.exists():
        return []

    records: List[Dict[str, Any]] = []
    try:
        for line in trades_file.read_text("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []

    # Return the last max_records sorted by ts_close descending
    records.sort(key=lambda r: r.get("ts_close", 0), reverse=True)
    return records[:max_records]
