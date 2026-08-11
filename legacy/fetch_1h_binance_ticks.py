import os
import json
import requests
import zipfile
import csv
import logging
from datetime import datetime
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- Configuration ---
BASE_DIR = r"E:\btc_binance_1h_ticks"
JSON_DIR = os.path.join(BASE_DIR, "json_data")  # ONLY json files here
META_DIR = os.path.join(BASE_DIR, "system_meta")  # Logs and completion markers
TEMP_DIR = os.path.join(BASE_DIR, "temp_downloads")  # Zips go here, then get deleted

SYMBOL = "BTCUSDT"
START_YEAR = 2020
END_YEAR = datetime.now().year
INTERVAL_SEC = 3600  # 60 minutes
MAX_WORKERS = 8  # Number of parallel months to process at once (Adjust based on your CPU/RAM)

# --- Quality gate thresholds ---
# A 1-hour chunk must satisfy all three to be saved; otherwise it is silently omitted.
# BTC/USDT spot aggTrades typically has 5k-80k ticks per hour; 1200 is a very conservative floor.
MIN_TICKS      = 1200          # minimum total tick count
MIN_COVERAGE   = 3_300_000     # max(t) must be >= 55 minutes in ms (catches truncated files)
MAX_START_DELAY = 600_000      # min(t) must be <= 10 minutes in ms (catches late-start files)

# Create the strict folder structure
for d in [JSON_DIR, META_DIR, TEMP_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)

# --- Logging Setup ---
log_file = os.path.join(META_DIR, "parallel_fetcher.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(processName)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)


def _passes_quality(ticks):
    """
    Returns (ok, reason) for a completed 1-hour tick list.
    Checks total count, temporal coverage, and late-start guard.
    """
    n = len(ticks)
    if n < MIN_TICKS:
        return False, f"{n} ticks < min {MIN_TICKS}"
    t_vals  = [tk["t"] for tk in ticks]
    max_t   = max(t_vals)
    min_t   = min(t_vals)
    if max_t < MIN_COVERAGE:
        return False, f"max_t={max_t/1000:.0f}s < 55min coverage"
    if min_t > MAX_START_DELAY:
        return False, f"min_t={min_t/1000:.0f}s > 10min start delay"
    return True, ""


def save_chunk(chunk_start_sec, ticks):
    """
    Saves the tick chunk to JSON_DIR if it passes the quality gate.

    Skips silently if the file already exists — this lets the fetch script
    re-run for a month that has a few missing hours (after validate_1h_data.py
    --completeness --fix removes the marker) without overwriting the hundreds
    of already-correct files in that month.
    """
    if not ticks:
        return

    slug = f"btc-updown-1h-{chunk_start_sec}"
    file_path = os.path.join(JSON_DIR, f"{slug}.json")

    if os.path.exists(file_path):
        return  # Already present and validated — do not overwrite

    ok, reason = _passes_quality(ticks)
    if not ok:
        logging.warning(f"[QUALITY SKIP] chunk {chunk_start_sec}: {reason}")
        return

    with open(file_path, "w") as f:
        json.dump({"slug": slug, "ticks": ticks}, f)


def process_monthly_archive(year, month):
    """Worker function: Downloads, parses, and cleans up a single month."""
    month_str = f"{month:02d}"
    marker_file = os.path.join(META_DIR, f"{year}_{month_str}_COMPLETED.marker")

    # 1. Check if this month is already fully processed
    if os.path.exists(marker_file):
        logging.info(f"[SKIP] {year}-{month_str} already completed. Skipping.")
        return f"{year}-{month_str} Skipped"

    zip_filename = f"{SYMBOL}-aggTrades-{year}-{month_str}.zip"
    csv_filename = f"{SYMBOL}-aggTrades-{year}-{month_str}.csv"
    url = f"https://data.binance.vision/data/spot/monthly/aggTrades/{SYMBOL}/{zip_filename}"
    temp_zip_path = os.path.join(TEMP_DIR, zip_filename)

    logging.info(f"[START] Processing {year}-{month_str}...")

    try:
        # 2. Download the ZIP into the temp folder
        logging.info(f"[DOWNLOAD] Fetching {year}-{month_str}...")
        with requests.get(url, stream=True) as r:
            if r.status_code != 200:
                logging.warning(f"[WARNING] No data found for {year}-{month_str} on Binance servers.")
                return f"{year}-{month_str} No Data"

            with open(temp_zip_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192 * 4):
                    if chunk:
                        f.write(chunk)

        # 3. Stream-parse the CSV directly from the ZIP (No extracting to disk)
        logging.info(f"[PARSE] Parsing data for {year}-{month_str}...")

        # Resume support: pick up where a previous interrupted run left off
        resume_file = os.path.join(META_DIR, f"{year}_{month_str}_RESUME.txt")
        resume_from_sec = 0
        if os.path.exists(resume_file):
            try:
                resume_from_sec = int(open(resume_file).read().strip())
                logging.info(f"[RESUME] {year}-{month_str}: continuing from chunk_start_sec={resume_from_sec}")
            except (ValueError, IOError):
                resume_from_sec = 0  # corrupt file — start from scratch

        with zipfile.ZipFile(temp_zip_path, 'r') as z:
            if csv_filename not in z.namelist():
                logging.error(f"[ERROR] CSV {csv_filename} missing inside zip.")
                return f"{year}-{month_str} Error: Missing CSV"

            with z.open(csv_filename) as f:
                lines = (line.decode('utf-8') for line in f)
                reader = csv.reader(lines)

                current_chunk_start_sec = None
                current_ticks = []

                for i, row in enumerate(reader):
                    if i == 0 and not row[0].isdigit():
                        continue  # Skip header

                    try:
                        raw_time = int(row[5])
                        # Binance switched transact_time from ms to µs in 2025 data.
                        # µs timestamps for 2020+ are > 1e15; ms timestamps are ~1e12.
                        if raw_time > 1_000_000_000_000_000:
                            transact_time_ms = raw_time // 1000  # µs -> ms
                        else:
                            transact_time_ms = raw_time           # already ms
                        price = float(row[1])
                        volume = float(row[2])
                        is_sell = str(row[6]).lower() == 'true'
                    except (IndexError, ValueError):
                        continue

                    transact_time_sec = transact_time_ms // 1000
                    chunk_start_sec = transact_time_sec - (transact_time_sec % INTERVAL_SEC)
                    chunk_start_ms = chunk_start_sec * 1000

                    # Skip rows already saved in a previous interrupted run
                    if chunk_start_sec <= resume_from_sec:
                        continue

                    if current_chunk_start_sec is None:
                        current_chunk_start_sec = chunk_start_sec

                    if chunk_start_sec != current_chunk_start_sec:
                        save_chunk(current_chunk_start_sec, current_ticks)
                        # Persist resume point so a future restart skips completed chunks
                        with open(resume_file, 'w') as rf:
                            rf.write(str(current_chunk_start_sec))
                        current_chunk_start_sec = chunk_start_sec
                        current_ticks = []

                    current_ticks.append({
                        "t": transact_time_ms - chunk_start_ms,
                        "price": price,
                        "volume": volume,
                        "is_sell": is_sell
                    })

                # Save final trailing chunk for the month
                if current_ticks:
                    save_chunk(current_chunk_start_sec, current_ticks)

        # 4. Mark as completely successful and remove the resume file
        if os.path.exists(resume_file):
            os.remove(resume_file)
        with open(marker_file, 'w') as mf:
            mf.write("Done.")
        logging.info(f"[SUCCESS] {year}-{month_str} completed perfectly.")
        return f"{year}-{month_str} Success"

    except Exception as e:
        logging.error(f"[FATAL ERROR] {year}-{month_str} failed: {e}")
        return f"{year}-{month_str} Failed"

    finally:
        # 5. AGGRESSIVE CLEANUP: Always delete the ZIP file whether it succeeded or crashed
        if os.path.exists(temp_zip_path):
            os.remove(temp_zip_path)
            logging.info(f"[CLEANUP] Deleted temporary zip for {year}-{month_str}")


def main():
    logging.info(f"[INIT] Output directory: {JSON_DIR}")

    # Generate the list of all months we need to process
    tasks = []
    current_year = datetime.now().year
    current_month = datetime.now().month

    for year in range(START_YEAR, END_YEAR + 1):
        for month in range(1, 13):
            if year == current_year and month >= current_month:
                continue  # Skip the current ongoing month and future months
            tasks.append((year, month))

    total_start_time = time.time()

    # Run the tasks in parallel
    logging.info(f"[INIT] Starting parallel execution with {MAX_WORKERS} workers...")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks to the worker pool
        futures = {executor.submit(process_monthly_archive, y, m): (y, m) for y, m in tasks}

        # Track completion
        for future in as_completed(futures):
            try:
                result = future.result()
                logging.info(f"[WORKER UPDATE] {result}")
            except Exception as exc:
                logging.error(f"[WORKER ERROR] Generated an exception: {exc}")

    total_time = time.time() - total_start_time
    logging.info(f"[FINISHED] All parallel tasks completed! Total time: {total_time / 60:.2f} minutes.")


if __name__ == "__main__":
    # Required for Windows multiprocessing
    main()