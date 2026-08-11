"""
data/scrape_historical_ptb.py — Batch Playwright scraper for historical Price-to-Beat data.

Scrapes the "Price to Beat" (Chainlink oracle open price) for each Polymarket BTC
up/down market slug from the Polymarket UI.

Extraction uses inner_text("body") on the rendered page, not raw HTML, so it
captures the displayed dollar amount rather than internal JSON fields.

Usage:
    python -m NN_Poly_bot.data.scrape_historical_ptb [--limit N] [--concurrency C]
    python -m NN_Poly_bot.data.scrape_historical_ptb --limit 100 --concurrency 3

Output: logs/btc_5m_logs/chainlink_prices.json
Format: {slug: {price_to_beat, source, scraped_at}}
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_DEFAULT_CONCURRENCY = 3          # browser workers in parallel
_DEFAULT_DELAY_MIN   = 1.5        # seconds between requests per worker
_DEFAULT_DELAY_MAX   = 3.5
_BATCH_SAVE_EVERY    = 50         # flush results to disk every N slugs
_BROWSER_RESTART_EVERY = 100      # restart browser every N slugs (prevents RAM leak)
_POLYMARKET_BASE     = "https://polymarket.com/event"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# Text variants to search for on the page (Polymarket may change label casing)
_PTB_TEXT_VARIANTS = ["Price to beat", "Price To Beat", "Price to Beat"]

# ---------------------------------------------------------------------------
# Shared price extraction helpers
# ---------------------------------------------------------------------------

def _extract_price_from_body(body: str) -> Optional[float]:
    """Try multiple regex patterns to extract PTB from rendered body text."""
    patterns = [
        r'Price to beat\s*\n?\s*\$([\d,]+\.?\d*)',
        r'Price [Tt]o [Bb]eat\s*[:\n\s]*\$?([\d,]+(?:\.\d+)?)',
        r'\$([\d,]+\.?\d*)\s*\n?\s*[Pp]rice to [Bb]eat',
        r'[Pp]rice to [Bb]eat[^$\n]{0,30}\$([\d,]+\.?\d*)',
    ]
    for pattern in patterns:
        m = re.search(pattern, body, re.IGNORECASE)
        if m:
            try:
                price = float(m.group(1).replace(",", ""))
                if price > 1000:
                    return price
            except (ValueError, AttributeError):
                continue
    return None


def _extract_ptb_from_json(data) -> Optional[float]:
    """
    Recursively search a parsed JSON dict/list for a PTB dollar amount.

    Checks dedicated PTB fields first, then text fields (description, question)
    via the existing regex, then recurses into nested dicts/lists.
    Returns first value > 1000.
    """
    if isinstance(data, list):
        for item in data:
            result = _extract_ptb_from_json(item)
            if result is not None:
                return result
        return None

    if not isinstance(data, dict):
        return None

    # Dedicated numeric fields Polymarket might expose directly
    for field in ("priceToBeat", "price_to_beat", "startPrice", "oraclePrice",
                  "initialPrice", "strikePrice", "resolutionPrice"):
        val = data.get(field)
        if val is not None:
            try:
                fval = float(str(val).replace(",", ""))
                if fval > 1000:
                    return fval
            except (ValueError, TypeError):
                pass

    # Text fields: parse with existing regex
    for field in ("description", "question", "title", "name", "details"):
        text = data.get(field)
        if text and isinstance(text, str) and len(text) > 3:
            result = _extract_price_from_body(text)
            if result is not None:
                return result

    # Recurse into nested structures (bounded depth via list length cap)
    for val in data.values():
        if isinstance(val, dict):
            result = _extract_ptb_from_json(val)
            if result is not None:
                return result
        elif isinstance(val, list) and len(val) < 30:
            for item in val:
                if isinstance(item, dict):
                    result = _extract_ptb_from_json(item)
                    if result is not None:
                        return result
    return None


def _save_sorted(path: Path, data: dict) -> None:
    """Save chainlink_prices.json sorted by slug key (chronological by timestamp suffix)."""
    sorted_data = dict(
        sorted(data.items(), key=lambda kv: int(kv[0].split("-")[-1]) if kv[0].split("-")[-1].isdigit() else 0)
    )
    with path.open("w", encoding="utf-8") as f:
        json.dump(sorted_data, f, indent=2)


def _extract_price_from_dom_sync(page, text_variant: str) -> Optional[float]:
    """Try DOM traversal at multiple parent depths for the given text variant."""
    locator = page.locator(f"text={text_variant}")
    for depth in [2, 1, 3]:
        try:
            el = locator
            for _ in range(depth):
                el = el.locator("..")
            text = el.inner_text()
            m = re.search(r'\$([\d,]+\.?\d*)', text)
            if m:
                price = float(m.group(1).replace(",", ""))
                if price > 1000:
                    return price
        except Exception:
            continue
    return None


async def _extract_price_from_dom_async(page, text_variant: str) -> Optional[float]:
    """Async version: DOM traversal at multiple parent depths."""
    locator = page.locator(f"text={text_variant}")
    for depth in [2, 1, 3]:
        try:
            el = locator
            for _ in range(depth):
                el = el.locator("..")
            text = await el.inner_text()
            m = re.search(r'\$([\d,]+\.?\d*)', text)
            if m:
                price = float(m.group(1).replace(",", ""))
                if price > 1000:
                    return price
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Core extraction — sync (used by live trader)
# ---------------------------------------------------------------------------

def fetch_price_to_beat_sync(slug: str) -> Optional[float]:
    """
    Multi-tier synchronous PTB fetch (used by live trader via live_features.py).

    Tier 1 — Playwright network interception: registers a response listener before
              navigation; the Polymarket SPA fetches its own market data when it
              renders — we capture that raw JSON from the page's own API calls
              before React renders it.  Much more reliable than DOM text-matching.
    Tier 2 — __NEXT_DATA__ embedded JSON: Next.js embeds initial props in the HTML
              immediately at DOMContentLoaded (no hydration wait needed).
    Tier 3 — DOM text selector + parent traversal (original approach).
    Tier 4 — Full body inner_text regex (original fallback).
    """
    # ── Playwright ─────────────────────────────────────────────────────────────
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("[PTB] playwright not installed: pip install playwright && playwright install chromium")
        return None

    url = f"{_POLYMARKET_BASE}/{slug}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                context = browser.new_context(user_agent=_USER_AGENT)
                page = context.new_page()
                page.route(
                    "**/*.{png,jpg,jpeg,gif,svg,woff,woff2,mp4,webm,ico}",
                    lambda r: r.abort()
                )

                # Tier 2: network interception — collect Gamma API responses
                _intercepted_resps: list = []

                def _on_response(response):
                    if ("gamma-api.polymarket.com" in response.url
                            and response.status == 200
                            and "json" in response.headers.get("content-type", "")):
                        _intercepted_resps.append(response)

                page.on("response", _on_response)
                page.goto(url, wait_until="domcontentloaded", timeout=25000)

                # Let any lazy API calls complete
                try:
                    page.wait_for_load_state("networkidle", timeout=8000)
                except Exception:
                    pass

                for resp in _intercepted_resps:
                    try:
                        data = resp.json()
                        price = _extract_ptb_from_json(data)
                        if price is not None:
                            return price
                    except Exception:
                        continue

                # Tier 2: __NEXT_DATA__ embedded JSON (available at DOMContentLoaded)
                try:
                    next_data = page.evaluate(
                        "() => { const el = document.getElementById('__NEXT_DATA__'); "
                        "return el ? el.textContent : null; }"
                    )
                    if next_data:
                        price = _extract_price_from_body(next_data)
                        if price is not None:
                            return price
                except Exception:
                    pass

                # Tier 3: DOM text selector + parent traversal
                found_variant = None
                for variant in _PTB_TEXT_VARIANTS:
                    try:
                        page.wait_for_selector(f"text={variant}", timeout=10000)
                        found_variant = variant
                        break
                    except Exception:
                        continue

                if found_variant is None:
                    try:
                        page.goto(url, wait_until="networkidle", timeout=35000)
                        for variant in _PTB_TEXT_VARIANTS:
                            try:
                                page.wait_for_selector(f"text={variant}", timeout=8000)
                                found_variant = variant
                                break
                            except Exception:
                                continue
                    except Exception:
                        pass

                if found_variant is not None:
                    price = _extract_price_from_dom_sync(page, found_variant)
                    if price is not None:
                        return price

                # Tier 4: full body regex
                try:
                    body = page.inner_text("body")
                    price = _extract_price_from_body(body)
                    if price is not None:
                        return price
                except Exception:
                    pass

                return None

            finally:
                try:
                    browser.close()
                except Exception:
                    pass

    except Exception as e:
        print(f"[PTB] fetch_price_to_beat_sync error for {slug}: {e}")
        return None


# ---------------------------------------------------------------------------
# Async extraction (batch scraper)
# ---------------------------------------------------------------------------

async def _fetch_ptb_page(page, slug: str) -> Optional[float]:
    """
    Async PTB extraction for the batch scraper (already-open Playwright page).

    Tier 1 — Network interception: catches the JSON responses the page fetches
              from its own backend when rendering — read before React renders.
    Tier 2 — __NEXT_DATA__ embedded JSON.
    Tier 3 — DOM text selector + parent traversal.
    Tier 4 — Full body inner_text regex.
    """
    url = f"{_POLYMARKET_BASE}/{slug}"
    _intercepted_resps: list = []

    def _on_response(response):
        if ("gamma-api.polymarket.com" in response.url
                and response.status == 200
                and "json" in response.headers.get("content-type", "")):
            _intercepted_resps.append(response)

    page.on("response", _on_response)
    try:
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=25000)
        except Exception:
            pass

        try:
            await page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass

        # Tier 2: process intercepted Gamma API responses
        for resp in _intercepted_resps:
            try:
                data = await resp.json()
                price = _extract_ptb_from_json(data)
                if price is not None:
                    return price
            except Exception:
                continue

        # Tier 3: __NEXT_DATA__ embedded JSON
        try:
            next_data = await page.evaluate(
                "() => { const el = document.getElementById('__NEXT_DATA__'); "
                "return el ? el.textContent : null; }"
            )
            if next_data:
                price = _extract_price_from_body(next_data)
                if price is not None:
                    return price
        except Exception:
            pass

        # Tier 3: DOM text selector + parent traversal
        found_variant = None
        for variant in _PTB_TEXT_VARIANTS:
            try:
                await page.wait_for_selector(f"text={variant}", timeout=10000)
                found_variant = variant
                break
            except Exception:
                continue

        if found_variant is None:
            try:
                await page.goto(url, wait_until="networkidle", timeout=35000)
                for variant in _PTB_TEXT_VARIANTS:
                    try:
                        await page.wait_for_selector(f"text={variant}", timeout=8000)
                        found_variant = variant
                        break
                    except Exception:
                        continue
            except Exception:
                pass

        if found_variant is not None:
            price = await _extract_price_from_dom_async(page, found_variant)
            if price is not None:
                return price

        # Tier 4: full body regex
        try:
            body = await page.inner_text("body")
            price = _extract_price_from_body(body)
            if price is not None:
                return price
        except Exception:
            pass

        return None

    except Exception:
        return None
    finally:
        try:
            page.remove_listener("response", _on_response)
        except Exception:
            pass


async def _worker(
    worker_id: int,
    queue: asyncio.Queue,
    results: dict,
    lock: asyncio.Lock,
    output_path: Path,
    existing: dict,
    delay_min: float,
    delay_max: float,
    p,                      # async_playwright instance
) -> None:
    """
    Async worker: owns one browser, processes slugs from the queue.
    Restarts browser every _BROWSER_RESTART_EVERY slugs to prevent RAM leak.
    Saves to disk every _BATCH_SAVE_EVERY slugs (shared across workers via lock).
    """
    browser = await p.chromium.launch(headless=True)
    context = await browser.new_context(user_agent=_USER_AGENT)
    page = await context.new_page()
    await page.route(
        "**/*.{png,jpg,jpeg,gif,svg,woff,woff2,mp4,webm,ico}",
        lambda r: r.abort()
    )

    slugs_processed = 0

    try:
        while True:
            try:
                slug = queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            max_retries = 3
            ptb = None
            for attempt in range(max_retries):
                ptb = await _fetch_ptb_page(page, slug)
                if ptb is not None:
                    break
                if attempt < max_retries - 1:
                    print(f"  [PTB] worker={worker_id} {slug}: attempt {attempt+1}/{max_retries} failed. Retrying...")
                    await asyncio.sleep(random.uniform(delay_min, delay_max))

            entry = {
                "price_to_beat": ptb,
                "source": "scraped" if ptb else "failed",
                "scraped_at": int(time.time()),
            }
            status = f"${ptb:,.2f}" if ptb else "FAILED"
            print(f"  [PTB] worker={worker_id} {slug}: {status}")

            async with lock:
                results[slug] = entry
                existing[slug] = entry

                # Periodic save to disk (unsorted — sort happens on final write only)
                if len(results) % _BATCH_SAVE_EVERY == 0:
                    with output_path.open("w", encoding="utf-8") as f:
                        json.dump(existing, f, indent=2)
                    done = sum(1 for v in existing.values()
                               if isinstance(v, dict) and v.get("price_to_beat"))
                    print(f"  [PTB] Saved checkpoint — {len(existing)} entries, {done} with price")

            slugs_processed += 1
            queue.task_done()

            # Restart browser to flush RAM
            if slugs_processed % _BROWSER_RESTART_EVERY == 0:
                try:
                    await browser.close()
                except Exception:
                    pass
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(user_agent=_USER_AGENT)
                page = await context.new_page()
                await page.route(
                    "**/*.{png,jpg,jpeg,gif,svg,woff,woff2,mp4,webm,ico}",
                    lambda r: r.abort()
                )

            await asyncio.sleep(random.uniform(delay_min, delay_max))

    finally:
        try:
            await browser.close()
        except Exception:
            pass


async def scrape_batch_async(
    slugs: list[str],
    output_path: Path,
    existing: dict,
    concurrency: int = _DEFAULT_CONCURRENCY,
    delay_min: float = _DEFAULT_DELAY_MIN,
    delay_max: float = _DEFAULT_DELAY_MAX,
) -> dict:
    """Scrape PTB for a list of slugs with N parallel browser workers."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        print("[PTB] playwright not installed: pip install playwright && playwright install chromium")
        return {}

    results: dict = {}
    lock = asyncio.Lock()
    queue: asyncio.Queue = asyncio.Queue()
    for slug in slugs:
        await queue.put(slug)

    async with async_playwright() as p:
        workers = [
            asyncio.create_task(
                _worker(i, queue, results, lock, output_path, existing,
                        delay_min, delay_max, p)
            )
            for i in range(min(concurrency, len(slugs)))
        ]
        await asyncio.gather(*workers)

    return results


# ---------------------------------------------------------------------------
# Slug discovery
# ---------------------------------------------------------------------------

def _get_all_slugs(project_root: Path) -> list[str]:
    """Get all market slugs from full_ticks directory, sorted chronologically."""
    ticks_dir = project_root / "logs" / "btc_5m_logs" / "full_ticks"
    if not ticks_dir.exists():
        return []
    return sorted(
        [p.stem.replace("_FULL", "") for p in ticks_dir.glob("*_FULL.json")],
        key=lambda s: int(s.split("-")[-1]) if s.split("-")[-1].isdigit() else 0
    )


# ---------------------------------------------------------------------------
# Retry-until-clean loop
# ---------------------------------------------------------------------------

def _scrape_until_clean(
    slugs: list[str],
    output_path: Path,
    existing: dict,
    concurrency: int,
    max_rounds: int = 10,
) -> dict:
    """
    Run scrape_batch_async in a retry loop until every slug has a valid price.

    After each round, any slug that still has price_to_beat=null is re-queued
    for the next round.  Stops early when:
      - All slugs resolved (clean exit), OR
      - A round produces zero new successes (those pages are genuinely unreachable).

    Intermediate results are flushed to disk after each round so progress is
    never lost on a crash or keyboard interrupt.
    """
    all_new: dict = {}
    remaining = list(slugs)

    for round_num in range(1, max_rounds + 1):
        if not remaining:
            break

        print(f"[PTB] --- Round {round_num}/{max_rounds}: {len(remaining)} slugs ---")
        new_results = asyncio.run(
            scrape_batch_async(remaining, output_path, existing, concurrency=concurrency)
        )
        all_new.update(new_results)
        existing.update(new_results)

        # Flush to disk after every round (crash safety)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)

        still_failing = [
            s for s, v in new_results.items()
            if not (isinstance(v, dict) and v.get("price_to_beat") and v.get("source") == "scraped")
        ]
        resolved_this_round = len(remaining) - len(still_failing)
        print(f"[PTB] Round {round_num}: {resolved_this_round} resolved, "
              f"{len(still_failing)} still failing.")

        if not still_failing:
            print("[PTB] All slugs resolved. Clean exit.")
            break

        if resolved_this_round == 0:
            print(f"[PTB] No progress in round {round_num} — "
                  f"{len(still_failing)} slugs appear permanently unreachable. Stopping.")
            break

        remaining = still_failing
        time.sleep(2.0)  # brief pause before next round to avoid rate-limiting

    return all_new


# ---------------------------------------------------------------------------
# Startup scan helpers
# ---------------------------------------------------------------------------

def get_slugs_needing_ptb(project_root: Path) -> list[str]:
    """
    Return slugs from full_ticks that are missing or have 'failed' PTB status.
    Used by both the CLI and the paper-trader startup scan.
    """
    output_path = project_root / "logs" / "btc_5m_logs" / "chainlink_prices.json"
    existing: dict = {}
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            pass

    already_ok = {
        slug for slug, v in existing.items()
        if isinstance(v, dict) and v.get("source") == "scraped" and v.get("price_to_beat")
    }
    all_slugs = _get_all_slugs(project_root)
    return [s for s in all_slugs if s not in already_ok]


def repair_ptb_background(project_root: Path, concurrency: int = 2) -> None:
    """
    Launch a daemon thread that scans for missing/failed PTB slugs and re-scrapes them.
    Non-blocking — returns immediately while the repair runs in the background.
    Intended to be called at paper_trader startup.
    """
    def _worker() -> None:
        slugs = get_slugs_needing_ptb(project_root)
        if not slugs:
            print("[PTB] Startup scan: all slugs have valid prices. Nothing to repair.")
            return
        print(f"[PTB] Startup scan: {len(slugs)} slugs need PTB (missing or failed). "
              f"Repairing in background with concurrency={concurrency}...")
        output_path = project_root / "logs" / "btc_5m_logs" / "chainlink_prices.json"
        existing: dict = {}
        if output_path.exists():
            try:
                with output_path.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                pass
        try:
            new_results = _scrape_until_clean(
                slugs, output_path, existing, concurrency=concurrency
            )
            _save_sorted(output_path, existing)
            ok = sum(1 for v in new_results.values()
                     if isinstance(v, dict) and v.get("price_to_beat"))
            print(f"[PTB] Background repair done: {ok}/{len(new_results)} resolved.")
        except Exception as e:
            print(f"[PTB] Background repair error: {e}")

    t = threading.Thread(target=_worker, daemon=True, name="ptb-repair")
    t.start()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(limit: int | None = None, concurrency: int = _DEFAULT_CONCURRENCY) -> None:
    """Main entry point for batch scraping."""
    project_root = Path(__file__).resolve().parents[2]
    output_path = project_root / "logs" / "btc_5m_logs" / "chainlink_prices.json"

    # Load existing results (resume capability)
    existing: dict = {}
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
            print(f"[PTB] Loaded {len(existing)} existing results from {output_path.name}")
        except Exception:
            pass

    # Get all slugs
    all_slugs = _get_all_slugs(project_root)
    if limit:
        all_slugs = all_slugs[:limit]

    # Skip slugs already successfully scraped
    already_done = {
        slug for slug, v in existing.items()
        if isinstance(v, dict) and v.get("source") == "scraped" and v.get("price_to_beat")
    }
    to_scrape = [s for s in all_slugs if s not in already_done]
    print(f"[PTB] Total: {len(all_slugs)} | Already done: {len(already_done)} | To scrape: {len(to_scrape)}")

    if not to_scrape:
        print("[PTB] Nothing to scrape.")
        return

    print(f"[PTB] Starting batch scrape — concurrency={concurrency}, "
          f"save every {_BATCH_SAVE_EVERY}, browser restart every {_BROWSER_RESTART_EVERY}")

    new_results = _scrape_until_clean(
        to_scrape, output_path, existing, concurrency=concurrency
    )

    # Final sorted save
    _save_sorted(output_path, existing)

    ok = sum(1 for v in new_results.values()
             if isinstance(v, dict) and v.get("price_to_beat"))
    print(f"[PTB] Done. {ok}/{len(new_results)} successful. Saved to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Batch scrape Polymarket Price-to-Beat")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=_DEFAULT_CONCURRENCY)
    args = parser.parse_args()
    main(limit=args.limit, concurrency=args.concurrency)
