import os
import json
import glob
from pathlib import Path

# --- CONFIGURATION ---
# Paths resolve relative to this script's location (legacy/ dir) → project root / logs / btc_5m_logs
_SCRIPT_DIR  = Path(__file__).resolve().parent.parent
BASE_LOG_DIR = _SCRIPT_DIR / "logs" / "btc_5m_logs"
FULL_LOG_DIR = BASE_LOG_DIR / "full_ticks"
SUMMARY_FILE = BASE_LOG_DIR / "market_summaries.json"


def reconstruct_summaries():
    summaries = []

    # 1. Find all full tick logs
    file_pattern = os.path.join(FULL_LOG_DIR, "*_FULL.json")
    files = glob.glob(file_pattern)

    print(f"🔍 Found {len(files)} FULL log files. Analyzing and recovering...\n")

    for file_path in files:
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                doc = json.load(f)
            except json.JSONDecodeError:
                print(f"⚠️  Skipping invalid JSON file: {file_path}")
                continue

        slug = doc.get("slug")
        ticks = doc.get("ticks", [])

        if not slug or not ticks:
            continue

        # 2. Determine the Winner
        # Since we don't have the live Gamma API, we look at the final prices reached in the logs.
        # The winner is the side that reached >= 0.90, or whichever side was highest at the end.
        max_yes = max(t.get("p_yes", 0) for t in ticks)
        max_no = max(t.get("p_no", 0) for t in ticks)
        last_tick = ticks[-1]

        if max_yes >= 0.90 and max_no < 0.90:
            winner = "Yes"
        elif max_no >= 0.90 and max_yes < 0.90:
            winner = "No"
        else:
            # Fallback if neither strictly hit 0.90 in the ticks (e.g., fast API resolution)
            winner = "Yes" if last_tick.get("p_yes", 0) > last_tick.get("p_no", 0) else "No"

        # 3. Compute Lowest Price (Exact copy of your ZeroLagLogger logic)
        target = "p_yes" if winner == "Yes" else "p_no"
        win_side_low = 2.0
        low_time = 0

        for t in ticks:
            p = t.get(target, 2.0)
            if 0.005 < p < win_side_low:
                win_side_low = p
                low_time = t.get("t", 0)

        if win_side_low > 1.5:
            win_side_low = 0

        # 4. Filter logic (skip markets where the lowest price was above 0.6)
        if win_side_low > 0.6:
            print(f"⛔ SKIPPED {slug}: winner '{winner}' lowest={win_side_low:.3f} > 0.6")
            continue

        # 5. Queue for saving
        summaries.append({
            "slug": slug,
            "winner": winner,
            "lowest_price": win_side_low,
            "lowest_price_time_ms": low_time
        })
        print(f"💾 Recovered: {slug} | winner={winner} | low={win_side_low:.3f}")

    # 6. Save back to the main file
    if not BASE_LOG_DIR.exists():
        BASE_LOG_DIR.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_FILE, 'w', encoding='utf-8') as f:
        json.dump(summaries, f, indent=2)

    print(f"\n✅ SUCCESS! Recreated {SUMMARY_FILE} with {len(summaries)} valid market summaries.")


if __name__ == "__main__":
    reconstruct_summaries()