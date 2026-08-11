import time
import threading
import requests
import os
import json
import math
from datetime import datetime, timedelta
from dateutil import parser
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, BalanceAllowanceParams, AssetType, OpenOrderParams
from py_clob_client.constants import POLYGON
from py_clob_client.order_builder.constants import BUY

load_dotenv()

# --- CONFIG ---
PRIVATE_KEY = os.getenv("POLYMARKET_PK")
WALLET_ADDRESS = os.getenv("POLYMARKET_FUNDER")
GAMMA_BASE = "https://gamma-api.polymarket.com"
ET_TZ = ZoneInfo("America/New_York")

if not PRIVATE_KEY or not WALLET_ADDRESS:
    raise RuntimeError(
        "POLYMARKET_PK and POLYMARKET_FUNDER are required for this deprecated "
        "real-order bot. Use the paper-trading path for research."
    )

SHARE_SIZE = 7
LEVELS = [0.27]
LOOKAHEAD_SLOTS = 30
SLEEP_INTERVAL = 30
FILL_POLL_INTERVAL = 1
API_RATE_LIMIT = 0.3

# --- CLIENT SETUP ---
# --- CLIENT SETUP ---
# 1. signature_type must be 2 for Brave Wallet/MetaMask (Gnosis Safe)
# 2. Ensure your PRIVATE_KEY is the 32-byte (64 char) hex string from Brave
client = ClobClient(
    "https://clob.polymarket.com",
    POLYGON,
    PRIVATE_KEY,
    funder=WALLET_ADDRESS,
    signature_type=2  # Changed from 1 to 2
)

# This derives the API keys using your Brave Private Key and the Proxy Address
client.set_api_creds(client.create_or_derive_api_creds())

# --- STATE ---
# All keys are normalised to lowercase for safety.
# We store BOTH the numeric market ID and the slug in here.
SESSION_HISTORY: set[str] = set()
active_tracking: dict = {}
tracking_lock = threading.Lock()
api_lock = threading.Lock()
last_api_call = 0.0


def log(msg, icon="ℹ️"):
    ts = datetime.now(ET_TZ).strftime("%H:%M:%S")
    print(f"[{ts}] {icon} {msg}", flush=True)


def block(market_id: str, slug: str | None = None):
    """Add a market to SESSION_HISTORY by both ID and slug (normalised)."""
    SESSION_HISTORY.add(market_id.lower())
    if slug:
        SESSION_HISTORY.add(slug.lower())


def is_blocked(market_id: str, slug: str | None = None) -> bool:
    if market_id.lower() in SESSION_HISTORY:
        return True
    if slug and slug.lower() in SESSION_HISTORY:
        return True
    return False


def api_call(fn, *args, **kwargs):
    global last_api_call
    with api_lock:
        gap = time.time() - last_api_call
        if gap < API_RATE_LIMIT:
            time.sleep(API_RATE_LIMIT - gap)
        result = fn(*args, **kwargs)
        last_api_call = time.time()
    return result


def get_balance():
    try:
        resp = api_call(client.get_balance_allowance,
                        params=BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
        return float(resp.get('balance', '0')) / 1_000_000
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# BOOTSTRAP — runs once at startup BEFORE anything else
# ---------------------------------------------------------------------------

def bootstrap_from_open_orders():
    """
    Fetch every open order. For each market found:
      1. Block it by numeric ID immediately.
      2. Look up the market in Gamma to get its slug and block that too.
      3. Restore into active_tracking so the fill monitor can cancel pairs.
    This ensures that no matter what identifier the main loop uses to look up
    a market, it will be blocked.
    """
    log("Scanning existing open orders...", "🔎")
    try:
        open_orders = api_call(client.get_orders, OpenOrderParams())
        if not open_orders:
            log("No existing open orders found.", "✅")
            return

        by_market: dict[str, list] = {}
        for o in open_orders:
            mid = o.get("market", "").lower()
            if mid:
                by_market.setdefault(mid, []).append(o)

        for mid, orders in by_market.items():
            # Block by ID first — this alone stops re-deployment even without slug
            block(mid)

            # Fetch the market from Gamma to get the slug and end time
            slug, end_time = _lookup_market_metadata(mid)
            if slug:
                block(mid, slug)

            # Rebuild active_tracking for fill monitor
            order_map = {}
            for o in orders:
                oid = o.get("id")
                side = o.get("outcome", o.get("side", "?"))
                price = float(o.get("price", LEVELS[0]))
                order_map[oid] = f"{side} @ {price}"

            with tracking_lock:
                active_tracking[mid] = {
                    "info": {
                        "slug": slug or f"(id:{mid[:10]}...)",
                        "end": end_time or (datetime.now(ET_TZ) + timedelta(hours=24)),
                    },
                    "levels": {
                        LEVELS[0]: {"orders": order_map, "filled": False}
                    },
                    "closed": False,
                }

            log(f"  Blocked market: {slug or mid[:16]}... ({len(orders)} order(s))", "📋")

        log(f"Bootstrap complete — {len(by_market)} market(s) blocked.", "✅")

    except Exception as e:
        log(f"Bootstrap error: {e}", "⚠️")


def _lookup_market_metadata(market_id: str):
    """Return (slug, end_datetime) for a market ID by querying Gamma, or (None, None)."""
    try:
        resp = requests.get(f"{GAMMA_BASE}/markets/{market_id}", timeout=5)
        if resp.status_code == 200:
            m = resp.json()
            slug = m.get("slug") or m.get("groupSlug") or m.get("conditionId")
            raw_end = m.get("endDate") or m.get("endDateIso")
            end_time = parser.isoparse(raw_end).astimezone(ET_TZ) if raw_end else None
            return slug, end_time
    except Exception:
        pass
    return None, None


# ---------------------------------------------------------------------------
# MARKET FETCH
# ---------------------------------------------------------------------------

def fetch_market_by_ts(ts: int):
    slug = f"btc-updown-5m-{ts}"
    try:
        resp = requests.get(f"{GAMMA_BASE}/events/slug/{slug}", timeout=5)
        if resp.status_code == 200:
            event = resp.json()
            if not event.get("markets"):
                return None
            m = event["markets"][0]
            raw_tokens = m.get("clobTokenIds", [])
            tokens = json.loads(raw_tokens) if isinstance(raw_tokens, str) else raw_tokens
            market_id = m["id"].lower()
            return {
                "id": market_id,
                "condition_id": m["conditionId"],
                "tokens": tokens,
                "end": parser.isoparse(m["endDate"]).astimezone(ET_TZ),
                "slug": m["slug"].lower(),
            }
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# DUPLICATE CHECK
# ---------------------------------------------------------------------------

def has_existing_activity(market_id: str, tokens: list, slug: str) -> bool:
    """
    Definitive guard. Checks (in order):
      1. SESSION_HISTORY (O(1), catches anything blocked so far)
      2. Live open orders from the API
      3. Conditional token balances
    Returns True (skip) or False (safe to deploy).
    """
    # Fast path — already blocked
    if is_blocked(market_id, slug):
        return True

    try:
        open_orders = api_call(client.get_orders, OpenOrderParams(market=market_id))

        if open_orders and len(open_orders) > 0:
            with tracking_lock:
                bot_placed = market_id in active_tracking
            if not bot_placed:
                _try_cancel_opposite_pair(open_orders, market_id)
            block(market_id, slug)
            return True

        for token_id in tokens:
            resp = api_call(client.get_balance_allowance,
                            params=BalanceAllowanceParams(
                                asset_type=AssetType.CONDITIONAL,
                                token_id=token_id))
            if float(resp.get('balance', '0')) > 0:
                block(market_id, slug)
                return True

    except Exception:
        # On any API error, be conservative
        block(market_id, slug)
        return True

    return False


def _try_cancel_opposite_pair(open_orders, market_id):
    try:
        if len(open_orders) != 2:
            return
        o1, o2 = open_orders[0], open_orders[1]
        same_price = abs(float(o1.get("price", 0)) + float(o2.get("price", 0)) - 1.0) < 0.01
        same_size  = abs(float(o1.get("size", 0)) - float(o2.get("size", 0))) < 0.01
        both_buy   = o1.get("side", "").upper() == "BUY" and o2.get("side", "").upper() == "BUY"
        if same_price and same_size and both_buy:
            api_call(client.cancel_orders, [o1["id"], o2["id"]])
            log(f"Cancelled external opposite pair on {market_id[:16]}...", "🧹")
    except Exception as e:
        log(f"Error cancelling external pair: {e}", "⚠️")




def _fill_monitor_loop():
    while True:
        try:
            _check_fills()
        except Exception as e:
            log(f"Fill monitor error: {e}", "⚠️")
        time.sleep(FILL_POLL_INTERVAL)


def _check_fills():
    with tracking_lock:
        snapshot = {
            mid: {
                "info": data["info"],
                "levels": {
                    price: {"orders": dict(ld["orders"]), "filled": ld["filled"]}
                    for price, ld in data["levels"].items()
                }
            }
            for mid, data in active_tracking.items()
            if not data.get("closed")
        }

    for mid, data in snapshot.items():
        for price, level_data in data["levels"].items():
            if level_data["filled"]:
                continue
            for oid, label in level_data["orders"].items():
                try:
                    order_info = api_call(client.get_order, oid)
                    if float(order_info.get("size_matched", 0)) > 0:
                        log(f"FILL: {label} on {data['info']['slug']} — cancelling pair.", "🎯")
                        with tracking_lock:
                            if mid in active_tracking and price in active_tracking[mid]["levels"]:
                                active_tracking[mid]["levels"][price]["filled"] = True
                        other_ids = [i for i in level_data["orders"] if i != oid]
                        if other_ids:
                            try:
                                api_call(client.cancel_orders, other_ids)
                                log(f"Cancelled opposite order(s).", "🗑️")
                            except Exception as ce:
                                log(f"Cancel error: {ce}", "⚠️")
                        break
                except Exception as e:
                    log(f"Order check error: {e}", "⚠️")


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

def main():
    log("FAIL-SAFE ENGINE: V7.0 (FOOLPROOF)", "🛡️")

    # Must run before fill monitor and main loop
    bootstrap_from_open_orders()

    fill_thread = threading.Thread(target=_fill_monitor_loop, daemon=True, name="FillMonitor")
    fill_thread.start()
    log(f"Fill monitor started (poll every {FILL_POLL_INTERVAL}s)", "🔍")

    while True:
        try:
            now_dt = datetime.now(ET_TZ)
            balance = get_balance()
            log(f"Balance: ${balance:.2f} | Blocked: {len(SESSION_HISTORY)}", "💳")

            current_slot = math.floor(time.time() / 300) * 300

            for i in range(1, LOOKAHEAD_SLOTS + 1):
                target_ts = current_slot + (i * 300)
                market = fetch_market_by_ts(target_ts)

                if not market:
                    continue

                # Gate 1: fast in-memory check
                if is_blocked(market['id'], market['slug']):
                    continue

                # Gate 2: market ends too soon
                if market['end'] < (now_dt + timedelta(minutes=2)):
                    block(market['id'], market['slug'])
                    continue

                # Gate 3: live API check (open orders / token balances)
                if has_existing_activity(market['id'], market['tokens'], market['slug']):
                    continue

                # All gates passed — deploy
                # Block immediately before placing any orders to prevent
                # any race condition with the fill monitor thread
                block(market['id'], market['slug'])
                log(f"Deploying {market['slug']}", "🚀")

                market_levels = {}
                for price in LEVELS:
                    orders_for_level = {}
                    for idx, token in enumerate(market["tokens"][:2]):
                        side = "UP" if idx == 0 else "DOWN"
                        try:
                            res = api_call(client.post_order, client.create_order(OrderArgs(
                                price=price, size=SHARE_SIZE, side=BUY, token_id=token
                            )))
                            if res.get("success"):
                                orders_for_level[res.get("orderID")] = f"{side} @ {price}"
                        except Exception as e:
                            log(f"Order error ({side}): {e}", "⚠️")

                    market_levels[price] = {"orders": orders_for_level, "filled": False}

                with tracking_lock:
                    active_tracking[market["id"]] = {
                        "info": market,
                        "levels": market_levels,
                        "closed": False,
                    }

            # Cleanup expired markets from active_tracking
            now_dt = datetime.now(ET_TZ)
            with tracking_lock:
                expired = [
                    mid for mid, data in active_tracking.items()
                    if now_dt > data["info"]["end"] + timedelta(minutes=5)
                ]
                for mid in expired:
                    log(f"Market ended: {active_tracking[mid]['info']['slug']}. Redeem in UI.", "🏁")
                    del active_tracking[mid]

            time.sleep(SLEEP_INTERVAL)

        except KeyboardInterrupt:
            log("Shutting down.", "👋")
            break
        except Exception as e:
            log(f"Loop error: {e}", "🚨")
            time.sleep(SLEEP_INTERVAL)


if __name__ == "__main__":
    main()
