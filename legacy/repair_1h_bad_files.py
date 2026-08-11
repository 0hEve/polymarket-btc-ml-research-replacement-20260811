#!/usr/bin/env python3
"""
repair_1h_bad_files.py

Repairs broken 1h Binance tick files created when Binance switched transact_time
from milliseconds to microseconds in 2025 data.  The fetcher's // 1000 then
produced milliseconds (not seconds), so INTERVAL_SEC=3600 became 3600 ms = 3.6s
windows instead of 1-hour windows.

Bad file format:  btc-updown-1h-{chunk_start_ms}.json  (32-char name, 13-digit ms timestamp)
Good file format: btc-updown-1h-{chunk_start_sec}.json (29-char name, 10-digit sec timestamp)

Reconstruction:
  chunk_start_us = chunk_start_ms * 1000
  tick_us_abs    = chunk_start_us + tick['t']          # tick['t'] is in microseconds
  tick_ms_abs    = tick_us_abs // 1000
  hour_sec       = (tick_ms_abs // 3_600_000) * 3600   # floor to 1-hour boundary
  correct_t_ms   = tick_ms_abs - hour_sec * 1000        # ms offset within hour
"""

import os
import json
import logging
from collections import defaultdict

# --- Configuration ---
JSON_DIR  = r"E:\btc_binance_1h_ticks\json_data"
LOG_FILE  = r"E:\btc_binance_1h_ticks\system_meta\repair.log"

# --- Quality gate (mirrors fetch_1h_binance_ticks.py thresholds) ---
MIN_TICKS       = 1200
MIN_COVERAGE    = 3_300_000   # max(t) >= 55 min in ms
MAX_START_DELAY = 600_000     # min(t) <= 10 min in ms

BAD_FNAME_LEN  = 32   # "btc-updown-1h-" (14) + 13-digit ms + ".json" (5)
GOOD_FNAME_LEN = 29   # "btc-updown-1h-" (14) + 10-digit sec + ".json" (5)
SLUG_PREFIX    = "btc-updown-1h-"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)


# ---------------------------------------------------------------------------
# Phase 1 — enumerate and group
# ---------------------------------------------------------------------------

def enumerate_and_group(json_dir):
    """
    Returns {hour_sec: [bad_filename, ...]} mapping.
    Prints counts of good vs bad files found.
    """
    logging.info("Scanning directory...")
    all_files = os.listdir(json_dir)

    good_count = sum(1 for f in all_files if len(f) == GOOD_FNAME_LEN)
    bad_files  = [f for f in all_files if len(f) == BAD_FNAME_LEN]

    logging.info(f"Found {len(bad_files):,} bad files and {good_count:,} good files")

    hour_groups = defaultdict(list)
    skipped = 0
    for fname in bad_files:
        try:
            chunk_start_ms = int(fname[len(SLUG_PREFIX):-5])   # chars 14 to -5
            hour_sec = (chunk_start_ms // 3_600_000) * 3600
            hour_groups[hour_sec].append(fname)
        except ValueError:
            logging.warning(f"Unexpected filename skipped: {fname}")
            skipped += 1

    if skipped:
        logging.warning(f"Skipped {skipped} unrecognised filenames.")

    logging.info(f"Grouped into {len(hour_groups):,} distinct hour buckets")
    return hour_groups


# ---------------------------------------------------------------------------
# Phase 2 — per-hour reconstruction
# ---------------------------------------------------------------------------

def reconstruct_ticks(hour_sec, fnames, json_dir):
    """
    Load all bad files for this hour, reconstruct ticks with correct ms offsets.

    Returns:
        ticks  — list of {"t": int_ms, "price": float, "volume": float, "is_sell": bool}
        failed — list of filenames that could not be read/parsed
    """
    hour_ms  = hour_sec * 1000
    ticks    = []
    failed   = []

    for fname in fnames:
        fpath          = os.path.join(json_dir, fname)
        chunk_start_ms = int(fname[len(SLUG_PREFIX):-5])
        chunk_start_us = chunk_start_ms * 1000          # Python int: no overflow

        try:
            with open(fpath, "r") as f:
                data = json.load(f)
        except Exception as e:
            logging.warning(f"  load error {fname}: {e}")
            failed.append(fname)
            continue

        for tick in data.get("ticks", []):
            try:
                tick_us_abs  = chunk_start_us + tick["t"]
                tick_ms_abs  = tick_us_abs // 1000
                correct_t_ms = tick_ms_abs - hour_ms

                if not (0 <= correct_t_ms < 3_600_000):
                    continue   # tick falls outside this hour (should not happen)

                ticks.append({
                    "t":       correct_t_ms,
                    "price":   tick["price"],
                    "volume":  tick["volume"],
                    "is_sell": tick["is_sell"],
                })
            except (KeyError, TypeError):
                continue

    return ticks, failed


def _passes_quality(ticks):
    """Returns (ok, reason). Mirrors the fetch script's quality gate."""
    n = len(ticks)
    if n < MIN_TICKS:
        return False, f"{n} ticks < min {MIN_TICKS}"
    t_vals = [tk["t"] for tk in ticks]
    max_t  = max(t_vals)
    min_t  = min(t_vals)
    if max_t < MIN_COVERAGE:
        return False, f"max_t={max_t/1000:.0f}s < 55min coverage"
    if min_t > MAX_START_DELAY:
        return False, f"min_t={min_t/1000:.0f}s > 10min start delay"
    return True, ""


def save_hour(hour_sec, new_ticks, json_dir, existing_ticks=None):
    """
    Write (or merge-and-rewrite) the good hourly file after quality check.
    Returns (n_saved, skipped_reason) where skipped_reason is "" on success.
    """
    if existing_ticks:
        combined = existing_ticks + new_ticks
    else:
        combined = new_ticks

    combined.sort(key=lambda x: x["t"])

    ok, reason = _passes_quality(combined)
    if not ok:
        logging.warning(f"  [QUALITY SKIP] hour {hour_sec}: {reason}")
        return 0, reason

    slug  = f"{SLUG_PREFIX}{hour_sec}"
    fpath = os.path.join(json_dir, f"{slug}.json")

    with open(fpath, "w") as f:
        json.dump({"slug": slug, "ticks": combined}, f)

    return len(combined), ""


def delete_bad_files(fnames, skip_set, json_dir):
    """Delete successfully-processed bad files; skip those in skip_set."""
    deleted = 0
    for fname in fnames:
        if fname in skip_set:
            continue
        try:
            os.remove(os.path.join(json_dir, fname))
            deleted += 1
        except OSError as e:
            logging.warning(f"  could not delete {fname}: {e}")
    return deleted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    hour_groups = enumerate_and_group(JSON_DIR)
    total_hours = len(hour_groups)

    if total_hours == 0:
        logging.info("No bad files found — nothing to repair.")
        return

    logging.info(f"Starting repair of {total_hours:,} hours...")

    hours_done      = 0
    hours_skipped   = 0   # quality-gate rejections
    ticks_written   = 0
    bad_deleted     = 0
    total_failed    = []

    for hour_sec in sorted(hour_groups.keys()):
        fnames = hour_groups[hour_sec]

        # --- reconstruct ---
        new_ticks, load_failures = reconstruct_ticks(hour_sec, fnames, JSON_DIR)
        failed_set = set(load_failures)
        total_failed.extend(load_failures)

        # --- load existing good file if this hour was already partially repaired ---
        good_fname = f"{SLUG_PREFIX}{hour_sec}.json"
        good_path  = os.path.join(JSON_DIR, good_fname)
        existing_ticks = None
        if os.path.exists(good_path):
            try:
                with open(good_path, "r") as f:
                    existing_ticks = json.load(f).get("ticks", [])
            except Exception as e:
                logging.warning(f"  could not read existing {good_fname}: {e} — will overwrite")

        # --- save (with quality gate) ---
        save_ok = False
        if new_ticks:
            try:
                n, skip_reason = save_hour(hour_sec, new_ticks, JSON_DIR, existing_ticks)
                if skip_reason:
                    # Quality gate rejected this hour — still delete bad source files
                    hours_skipped += 1
                    save_ok = True
                else:
                    ticks_written += n
                    hours_done    += 1
                    save_ok        = True
            except Exception as e:
                logging.error(f"  save failed for hour {hour_sec}: {e}")
        elif existing_ticks is not None:
            # Good file already exists and all bad files for this hour failed to
            # load — nothing new to write, but still delete the (unreadable) bad files.
            save_ok = True
        else:
            logging.warning(f"  hour {hour_sec}: no ticks reconstructed, no existing file — skipping")

        # --- delete bad files only after a successful save (or quality skip) ---
        if save_ok:
            bad_deleted += delete_bad_files(fnames, failed_set, JSON_DIR)

        if hours_done > 0 and hours_done % 100 == 0:
            logging.info(
                f"  progress: {hours_done}/{total_hours} hours | "
                f"{ticks_written:,} ticks | {bad_deleted:,} deleted"
            )

    logging.info(
        f"\n=== REPAIR COMPLETE ===\n"
        f"  Hours saved     : {hours_done:,} / {total_hours:,}\n"
        f"  Hours quality-skipped: {hours_skipped:,} (insufficient data — re-fetch needed)\n"
        f"  Ticks written   : {ticks_written:,}\n"
        f"  Bad files removed: {bad_deleted:,}\n"
        f"  Files with errors: {len(total_failed):,}"
    )
    if total_failed:
        logging.warning("Files that could not be processed:")
        for fname in total_failed[:30]:
            logging.warning(f"  {fname}")
        if len(total_failed) > 30:
            logging.warning(f"  ... and {len(total_failed) - 30} more (see log)")


if __name__ == "__main__":
    main()
