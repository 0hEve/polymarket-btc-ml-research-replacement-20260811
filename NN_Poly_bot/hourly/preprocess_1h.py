"""
hourly/preprocess_1h.py — Preprocess all Binance 1h tick files to a parquet feature store.

Usage:
    python -m NN_Poly_bot.hourly.preprocess_1h [--data-dir PATH] [--out PATH]

Processes one file at a time (handles 138GB+ of raw ticks without OOM).
Re-runnable: skips files already in the parquet store (incremental updates).

Output parquet schema (one row per file):
    slug          str       btc-updown-1h-1577836800
    unix_ts       int       1577836800
    label         float32   1.0 / 0.0 / 0.5
    features      object    np.ndarray shape [360, 40] stored as bytes
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import os
import concurrent.futures

import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.hourly.data_loader_1h import (
    load_binance_1h_file,
    get_all_1h_paths,
    compute_1h_label,
    slug_to_unix_ts,
)
from NN_Poly_bot.hourly.feature_eng_1h import build_feature_grid, N_STEPS, N_FEATURES

# Write a temporary batch parquet every N new rows to bound peak RAM.
# At 19 KB/row this caps in-memory list at ~38 MB.
BATCH_WRITE_SIZE = 2000

def _process_single_file(path: Path) -> dict:
    """Worker function for multiprocessing extraction."""
    slug = path.stem
    try:
        file_data = load_binance_1h_file(path)
        ticks     = file_data["ticks"]
        unix_ts   = slug_to_unix_ts(slug) or 0
        label     = compute_1h_label(ticks)
        features  = build_feature_grid(ticks, unix_ts=unix_ts)  # [360, 40]

        if not np.all(np.isfinite(features)):
            features = np.where(np.isfinite(features), features, 0.0).astype(np.float32)

        return {
            "slug":     slug,
            "unix_ts":  unix_ts,
            "label":    float(label),
            "features": features.tobytes(),
            "ok": True,
        }
    except Exception as e:
        return {"slug": slug, "error": str(e), "ok": False}


def _flush_batch(batch_rows: list[dict], batch_dir: Path, batch_idx: int) -> Path:
    """Serialize a batch of rows to a numbered temp parquet file."""
    batch_path = batch_dir / f"batch_{batch_idx:05d}.parquet"
    df = pd.DataFrame(batch_rows)
    df["label"]   = df["label"].astype(np.float32)
    df["unix_ts"] = df["unix_ts"].astype(np.int64)
    df.to_parquet(batch_path, index=False)
    return batch_path


def _merge_and_save(out_path: Path, batch_paths: list[Path], existing_slugs: set[str]) -> int:
    """Read existing parquet + all batch files, merge, sort, write final parquet.

    Returns total row count saved.
    """
    all_dfs: list[pd.DataFrame] = []
    if out_path.exists() and existing_slugs:
        all_dfs.append(pd.read_parquet(out_path))
    for bp in batch_paths:
        all_dfs.append(pd.read_parquet(bp))

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.sort_values("unix_ts", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    combined.to_parquet(out_path, index=False)

    # Clean up temp batch files
    for bp in batch_paths:
        bp.unlink(missing_ok=True)
    return len(combined)


def preprocess_to_parquet(
    data_dir: Path,
    out_path: Path,
    max_files: int | None = None,
) -> None:
    """Process all Binance 1h files and save features to parquet.

    Incremental: loads existing parquet and skips already-processed slugs.
    Batched writes: flushes every BATCH_WRITE_SIZE rows to a temp parquet so
    the in-memory list never exceeds ~38 MB regardless of dataset size.
    Crash-safe: leftover batch files from a previous run are merged first.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    batch_dir = out_path.parent / "_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)

    # --- Crash recovery: merge any leftover batch files from a prior run ---
    leftover = sorted(batch_dir.glob("batch_*.parquet"))
    if leftover:
        print(f"[preprocess_1h] Found {len(leftover)} leftover batch file(s); merging before starting.")
        existing_slugs_tmp: set[str] = set()
        if out_path.exists():
            try:
                existing_slugs_tmp = set(pd.read_parquet(out_path, columns=["slug"])["slug"].tolist())
            except Exception:
                pass
        _merge_and_save(out_path, leftover, existing_slugs_tmp)
        print("[preprocess_1h] Leftover batches merged.")

    # --- Load existing slugs to skip already-processed files ---
    existing_slugs: set[str] = set()
    if out_path.exists():
        try:
            existing_df = pd.read_parquet(out_path, columns=["slug"])
            existing_slugs = set(existing_df["slug"].tolist())
            print(f"[preprocess_1h] Found {len(existing_slugs)} existing records in {out_path}")
        except Exception as e:
            print(f"[preprocess_1h] Could not read existing parquet: {e}; rebuilding")

    all_paths = get_all_1h_paths(data_dir)
    if max_files:
        all_paths = all_paths[:max_files]

    paths_to_process = [p for p in all_paths if p.stem not in existing_slugs]
    n_expected = len(paths_to_process)
    n_total    = len(all_paths)
    n_skip     = n_total - n_expected

    batch_rows: list[dict] = []
    batch_paths: list[Path] = []
    batch_idx   = 0
    n_ok        = 0
    n_err       = 0
    t_start     = time.time()

    if n_expected > 0:
        max_workers = min(32, os.cpu_count() or 4)
        print(f"[preprocess_1h] Dispatching {n_expected} files over {max_workers} workers...")

        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {executor.submit(_process_single_file, p): p for p in paths_to_process}

            for idx, future in enumerate(concurrent.futures.as_completed(future_to_path), start=1):
                res = future.result()
                if res["ok"]:
                    batch_rows.append({
                        "slug": res["slug"],
                        "unix_ts": res["unix_ts"],
                        "label": res["label"],
                        "features": res["features"],
                    })
                    n_ok += 1
                else:
                    n_err += 1
                    if n_err <= 5:
                        print(f"[preprocess_1h] Error in {res['slug']}: {res['error']}")

                # Flush batch to disk to keep RAM bounded
                if len(batch_rows) >= BATCH_WRITE_SIZE:
                    p = _flush_batch(batch_rows, batch_dir, batch_idx)
                    batch_paths.append(p)
                    batch_idx += 1
                    batch_rows = []
                    print(f"[preprocess_1h] Flushed batch {batch_idx} ({BATCH_WRITE_SIZE} rows) to disk")

                if idx % 500 == 0 or idx == n_expected:
                    elapsed = time.time() - t_start
                    rate    = idx / max(elapsed, 1.0)
                    total_done = n_ok + n_skip
                    print(f"[preprocess_1h] {total_done}/{n_total} | ok={n_ok} skip={n_skip} err={n_err} | {rate:.1f} files/s")

    # Flush any remaining rows
    if batch_rows:
        p = _flush_batch(batch_rows, batch_dir, batch_idx)
        batch_paths.append(p)

    if not batch_paths:
        print("[preprocess_1h] No new files to process.")
        return

    print(f"[preprocess_1h] Merging {len(batch_paths)} batch file(s) into {out_path} ...")
    total = _merge_and_save(out_path, batch_paths, existing_slugs)
    elapsed = time.time() - t_start
    print(f"[preprocess_1h] Done. Saved {total} records to {out_path} ({elapsed:.1f}s)")


def load_feature_parquet(parquet_path: Path) -> pd.DataFrame:
    """Load the feature parquet and deserialize the features column.

    Returns DataFrame with additional 'features_array' column of shape [120, 40].
    """
    df = pd.read_parquet(parquet_path)

    def _deserialize(b: bytes) -> np.ndarray:
        return np.frombuffer(b, dtype=np.float32).reshape(N_STEPS, N_FEATURES)

    df["features_array"] = df["features"].apply(_deserialize)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Binance 1h ticks to parquet")
    parser.add_argument("--data-dir", default="E:/btc_binance_1h_ticks/json_data",
                        help="Directory containing btc-updown-1h-*.json files")
    parser.add_argument("--out", default=None,
                        help="Output parquet path (default: NN_Poly_bot/artifacts/hourly/binance_1h_features.parquet)")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Limit number of files to process (for testing)")
    args = parser.parse_args()

    config   = load_config()
    out_path = Path(args.out) if args.out else config.artifacts_root / "hourly" / "binance_1h_features.parquet"
    data_dir = Path(args.data_dir)

    print(f"[preprocess_1h] data_dir = {data_dir}")
    print(f"[preprocess_1h] out_path = {out_path}")

    preprocess_to_parquet(data_dir=data_dir, out_path=out_path, max_files=args.max_files)
