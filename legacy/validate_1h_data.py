#!/usr/bin/env python3
"""
validate_1h_data.py

Two independent audit modes for 1-hour Binance tick files.

QUALITY MODE (default)
  Scans all existing files and flags any that fail the quality gate:
    - Minimum 1200 ticks
    - max(t) >= 3,300,000 ms  (data extends to at least 55 min into the hour)
    - min(t) <= 600,000 ms    (data starts within the first 10 min of the hour)

COMPLETENESS MODE  (--completeness)
  Enumerates every expected hour slot from START_YEAR to last full month and
  reports any slots where the file is entirely absent.  Unlike the quality
  mode it does NOT read file contents — it only checks for existence.

In both modes:
  - Default (no --fix): dry-run reporting only, nothing is deleted.
  - With --fix        : bad/missing files are handled and the month's
    COMPLETED.marker is removed so fetch_1h_binance_ticks.py re-downloads
    only the affected months.  fetch_1h_binance_ticks.py will skip existing
    good files and only create the ones that are missing.

Usage:
    python validate_1h_data.py                        # quality dry run
    python validate_1h_data.py --fix                  # quality fix
    python validate_1h_data.py --completeness         # completeness dry run
    python validate_1h_data.py --completeness --fix   # completeness fix
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone

# --- Configuration ---
JSON_DIR = r"E:\btc_binance_1h_ticks\json_data"
META_DIR = r"E:\btc_binance_1h_ticks\system_meta"
LOG_FILE = os.path.join(META_DIR, "validate.log")

MIN_TICKS       = 1200
MIN_COVERAGE    = 3_300_000   # max(t) >= 55 min in ms
MAX_START_DELAY = 600_000     # min(t) <= 10 min in ms

GOOD_FNAME_LEN = 29   # btc-updown-1h-XXXXXXXXXX.json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)


def check_file(fpath):
    """
    Returns (ok, reason, n_ticks, max_t_s) for a single JSON tick file.
    On JSON parse failure returns (False, "parse error: ...", 0, 0).
    """
    try:
        with open(fpath, "r") as f:
            data = json.load(f)
    except Exception as e:
        return False, f"parse error: {e}", 0, 0

    ticks = data.get("ticks", [])
    n = len(ticks)

    if n < MIN_TICKS:
        return False, f"{n} ticks < min {MIN_TICKS}", n, 0

    t_vals = [tk["t"] for tk in ticks]
    max_t  = max(t_vals)
    min_t  = min(t_vals)

    if max_t < MIN_COVERAGE:
        return False, f"max_t={max_t/1000:.0f}s < 55min coverage", n, max_t / 1000
    if min_t > MAX_START_DELAY:
        return False, f"min_t={min_t/1000:.0f}s > 10min start delay", n, max_t / 1000

    return True, "", n, max_t / 1000


def month_for_chunk(chunk_start_sec):
    """Returns (year, month) for a given chunk_start_sec."""
    dt = datetime.fromtimestamp(chunk_start_sec, tz=timezone.utc)
    return dt.year, dt.month


def marker_path(year, month):
    return os.path.join(META_DIR, f"{year}_{month:02d}_COMPLETED.marker")


# ---------------------------------------------------------------------------
# START_YEAR must match fetch_1h_binance_ticks.py
# ---------------------------------------------------------------------------
START_YEAR = 2020


def _invalidate_markers(months_set, fix_mode):
    """Remove COMPLETED markers for every (year, month) in months_set."""
    removed = 0
    for year, month in sorted(months_set):
        mp = marker_path(year, month)
        if os.path.exists(mp):
            if fix_mode:
                try:
                    os.remove(mp)
                    removed += 1
                    logging.info(f"  invalidated marker {year}-{month:02d}")
                except OSError as e:
                    logging.error(f"  could not remove marker {year}-{month:02d}: {e}")
            else:
                logging.info(f"  would invalidate marker {year}-{month:02d}")
        else:
            logging.info(f"  no marker for {year}-{month:02d} (fetch will create it)")
    return removed


# ---------------------------------------------------------------------------
# Quality audit
# ---------------------------------------------------------------------------

def run_quality_check(fix_mode):
    """Scan all existing good files for quality violations."""
    if fix_mode:
        logging.info("[QUALITY] Fix mode — bad files and their markers will be removed.")
    else:
        logging.info("[QUALITY] Dry-run mode — reporting only. Pass --fix to act.")

    all_files     = sorted(f for f in os.listdir(JSON_DIR) if len(f) == GOOD_FNAME_LEN)
    total         = len(all_files)
    logging.info(f"Scanning {total:,} files...")

    bad_files     = []
    months_to_fix = set()
    checked       = 0

    for fname in all_files:
        fpath = os.path.join(JSON_DIR, fname)
        ok, reason, n_ticks, max_t_s = check_file(fpath)

        if not ok:
            chunk_start_sec = int(fname[len("btc-updown-1h-"):-5])
            year, month = month_for_chunk(chunk_start_sec)
            bad_files.append((fname, reason, n_ticks, max_t_s, year, month))
            months_to_fix.add((year, month))
            logging.warning(f"  BAD  {fname}  [{reason}]  ({year}-{month:02d})")

        checked += 1
        if checked % 5000 == 0:
            logging.info(f"  {checked:,}/{total:,} checked  bad so far: {len(bad_files):,}")

    logging.info(
        f"\n=== QUALITY SCAN COMPLETE ===\n"
        f"  Files checked    : {checked:,}\n"
        f"  Bad files found  : {len(bad_files):,}\n"
        f"  Months affected  : {len(months_to_fix):,}"
    )

    if not bad_files:
        logging.info("All files pass the quality gate.")
        return

    if not fix_mode:
        logging.info("Dry run — pass --fix to delete bad files and invalidate markers.")
        return

    deleted = 0
    for fname, reason, _, _, year, month in bad_files:
        fpath = os.path.join(JSON_DIR, fname)
        try:
            os.remove(fpath)
            deleted += 1
            logging.info(f"  deleted {fname}  ({reason})")
        except OSError as e:
            logging.error(f"  could not delete {fname}: {e}")

    removed = _invalidate_markers(months_to_fix, fix_mode)

    logging.info(
        f"\n=== QUALITY FIX COMPLETE ===\n"
        f"  Files deleted    : {deleted:,}\n"
        f"  Markers removed  : {removed:,}\n"
        f"  Re-run fetch_1h_binance_ticks.py — it will skip existing good files\n"
        f"  and only create the files that were deleted."
    )


# ---------------------------------------------------------------------------
# Completeness audit
# ---------------------------------------------------------------------------

def _iter_expected_hours(end_dt):
    """
    Yield (year, month, hour_sec) for every expected 1-hour slot from
    START_YEAR-01-01 00:00 UTC up to (but not including) end_dt.
    """
    current = datetime(START_YEAR, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    while current < end_dt:
        yield current.year, current.month, int(current.timestamp())
        current = datetime.fromtimestamp(current.timestamp() + 3600, tz=timezone.utc)


def run_completeness_check(fix_mode):
    """
    Enumerate every expected hour slot and flag any where the file is missing.
    Does NOT read file contents — existence check only.
    """
    if fix_mode:
        logging.info("[COMPLETENESS] Fix mode — markers for months with missing files will be removed.")
    else:
        logging.info("[COMPLETENESS] Dry-run mode. Pass --fix to invalidate markers.")

    now = datetime.now(tz=timezone.utc)
    # Only check up to the last fully completed month
    if now.month == 1:
        end_dt = datetime(now.year - 1, 12, 1, tzinfo=timezone.utc)
    else:
        end_dt = datetime(now.year, now.month, 1, tzinfo=timezone.utc)

    logging.info(
        f"Checking all hour slots from {START_YEAR}-01-01 to "
        f"{end_dt.year}-{end_dt.month - 1 or 12:02d} (last full month)..."
    )

    # Build a set of files that exist for O(1) lookups
    existing = {f for f in os.listdir(JSON_DIR) if len(f) == GOOD_FNAME_LEN}

    missing_by_month = {}   # {(year, month): [hour_sec, ...]}
    checked  = 0
    missing  = 0

    for year, month, hour_sec in _iter_expected_hours(end_dt):
        fname = f"btc-updown-1h-{hour_sec}.json"
        checked += 1

        if fname not in existing:
            missing += 1
            key = (year, month)
            if key not in missing_by_month:
                missing_by_month[key] = []
            missing_by_month[key].append(hour_sec)

        if checked % 10_000 == 0:
            logging.info(f"  {checked:,} slots checked  missing so far: {missing:,}")

    logging.info(
        f"\n=== COMPLETENESS SCAN COMPLETE ===\n"
        f"  Hour slots expected : {checked:,}\n"
        f"  Missing files       : {missing:,}\n"
        f"  Months with gaps    : {len(missing_by_month):,}"
    )

    if not missing_by_month:
        logging.info("All expected hour files are present.")
        return

    for (y, m), slots in sorted(missing_by_month.items()):
        logging.info(f"  {y}-{m:02d}: {len(slots)} missing  "
                     f"(first: btc-updown-1h-{slots[0]}.json)")

    if not fix_mode:
        logging.info(
            "Dry run — pass --fix to invalidate month markers.\n"
            "fetch_1h_binance_ticks.py will then re-download those months and\n"
            "skip existing files, creating only the missing hour files."
        )
        return

    removed = _invalidate_markers(set(missing_by_month.keys()), fix_mode)

    logging.info(
        f"\n=== COMPLETENESS FIX COMPLETE ===\n"
        f"  Markers removed : {removed:,}\n"
        f"  Re-run fetch_1h_binance_ticks.py to fill the {missing:,} missing files."
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    fix_mode          = "--fix"          in sys.argv
    completeness_mode = "--completeness" in sys.argv

    if completeness_mode:
        run_completeness_check(fix_mode)
    else:
        run_quality_check(fix_mode)


if __name__ == "__main__":
    main()
