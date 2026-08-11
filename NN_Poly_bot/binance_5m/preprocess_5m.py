"""
binance_5m/preprocess_5m.py — Preprocess Binance 1h files into 5m window parquet shards.

Usage:
    python -m NN_Poly_bot.binance_5m.preprocess_5m [--data-dir PATH] [--out-dir PATH]
    python -m NN_Poly_bot.binance_5m.preprocess_5m --max-files 120  # quick test

Reads all btc-updown-1h-*.json from data-dir, slices each into 12 five-minute
windows, computes 40 features per window at 1s resolution, and writes chunked
parquet shards.

Output layout (under artifacts/binance_5m/):
    shards/
        shard_000.parquet   (10,000 rows each)
        shard_001.parquet
        ...
    preprocess_meta.json    (tracks processed 1h slugs, counts)

Parquet schema per row:
    slug        str       "btc-updown-1h-1577836800-w03"
    unix_ts     int64     window-start Unix timestamp (seconds)
    label       float32   1.0 = up, 0.0 = down, 0.5 = neutral
    features    bytes     float16 .tobytes(), shape [300, 40]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.hourly.data_loader_1h import get_all_1h_paths, slug_to_unix_ts
from NN_Poly_bot.binance_5m.data_loader_5m import (
    load_binance_1h_file,
    slice_1h_to_5m_windows,
    compute_5m_label,
)
from NN_Poly_bot.binance_5m.feature_eng_5m import build_feature_grid_5m, N_STEPS, N_FEATURES


SHARD_SIZE: int = 10_000   # rows per parquet shard
CHECKPOINT_EVERY: int = 2_000  # save meta every N 1h files (crash recovery)
META_FILE: str  = "preprocess_meta.json"


def _load_meta(out_dir: Path) -> dict:
    """Load preprocessing metadata (or return empty dict if not found)."""
    meta_path = out_dir / META_FILE
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"processed_1h_slugs": [], "total_windows": 0, "n_shards": 0}


def _save_meta(out_dir: Path, meta: dict) -> None:
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _write_shard(rows: list[dict], shard_dir: Path, shard_idx: int) -> Path:
    """Write a batch of rows to a numbered shard parquet file."""
    shard_path = shard_dir / f"shard_{shard_idx:03d}.parquet"
    df = pd.DataFrame(rows)
    df["label"]   = df["label"].astype(np.float32)
    df["unix_ts"] = df["unix_ts"].astype(np.int64)
    df.to_parquet(shard_path, index=False)
    return shard_path


def preprocess_to_shards(
    data_dir: Path,
    out_dir: Path,
    max_files: int | None = None,
) -> None:
    """Process all Binance 1h files and write 5m window features to parquet shards.

    Incremental: reads metadata to skip already-processed 1h slugs.
    Each output row is one 5m window with float16 features.

    Args:
        data_dir:  Directory containing btc-updown-1h-*.json files.
        out_dir:   Output directory (artifacts/binance_5m/).
        max_files: Limit number of 1h files (for testing).
    """
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    meta = _load_meta(out_dir)
    processed_set = set(meta.get("processed_1h_slugs", []))
    shard_idx  = int(meta.get("n_shards", 0))
    total_wins = int(meta.get("total_windows", 0))

    all_paths = get_all_1h_paths(data_dir)
    if max_files:
        all_paths = all_paths[:max_files]

    n_total = len(all_paths)
    n_skip  = 0
    n_ok    = 0
    n_err   = 0
    t_start = time.time()

    buffer: list[dict] = []

    print(f"[preprocess_5m] {n_total} 1h files found, {len(processed_set)} already processed")
    print(f"[preprocess_5m] data_dir={data_dir}")
    print(f"[preprocess_5m] out_dir={out_dir}")
    print(f"[preprocess_5m] Existing: {total_wins} windows, {shard_idx} shards")

    for idx, path in enumerate(all_paths, start=1):
        h_slug = path.stem
        if h_slug in processed_set:
            n_skip += 1
            continue

        try:
            file_data  = load_binance_1h_file(path)
            ticks      = file_data["ticks"]
            hour_ts    = slug_to_unix_ts(h_slug) or 0
            windows    = slice_1h_to_5m_windows(ticks, hour_unix_ts=hour_ts)

            for win_ticks, win_ts, win_idx in windows:
                label    = compute_5m_label(win_ticks)
                features = build_feature_grid_5m(win_ticks, unix_ts=win_ts)  # [300, 40]

                if not np.all(np.isfinite(features)):
                    features = np.where(np.isfinite(features), features, 0.0).astype(np.float32)

                # Store as float16 to halve storage (training converts back to float32)
                win_slug = f"{h_slug}-w{win_idx:02d}"
                buffer.append({
                    "slug":     win_slug,
                    "unix_ts":  win_ts,
                    "label":    float(label),
                    "features": features.astype(np.float16).tobytes(),
                })

            processed_set.add(h_slug)
            n_ok += 1

        except Exception as e:
            n_err += 1
            if n_err <= 10:
                print(f"[preprocess_5m] Error in {path.name}: {e}")
            continue

        # Flush shard when buffer is full
        if len(buffer) >= SHARD_SIZE:
            _write_shard(buffer[:SHARD_SIZE], shard_dir, shard_idx)
            total_wins += len(buffer[:SHARD_SIZE])
            shard_idx  += 1
            buffer      = buffer[SHARD_SIZE:]
            meta["processed_1h_slugs"] = list(processed_set)
            meta["total_windows"]      = total_wins
            meta["n_shards"]           = shard_idx
            _save_meta(out_dir, meta)

        # Checkpoint meta every CHECKPOINT_EVERY files so a crash loses at most 2000 files
        if n_ok > 0 and n_ok % CHECKPOINT_EVERY == 0:
            meta["processed_1h_slugs"] = list(processed_set)
            meta["total_windows"]      = total_wins + len(buffer)
            meta["n_shards"]           = shard_idx
            _save_meta(out_dir, meta)
            print(f"[preprocess_5m] Checkpoint: {n_ok} markets saved to meta")

        if idx % 500 == 0 or idx == n_total:
            elapsed = time.time() - t_start
            rate    = idx / max(elapsed, 1.0)
            print(f"[preprocess_5m] {idx}/{n_total} 1h files | "
                  f"ok={n_ok} skip={n_skip} err={n_err} | "
                  f"{rate:.1f} files/s | "
                  f"shards={shard_idx} wins={total_wins + len(buffer)}")

    # Flush remaining rows (partial shard)
    if buffer:
        _write_shard(buffer, shard_dir, shard_idx)
        total_wins += len(buffer)
        shard_idx  += 1

    meta["processed_1h_slugs"] = list(processed_set)
    meta["total_windows"]      = total_wins
    meta["n_shards"]           = shard_idx
    _save_meta(out_dir, meta)

    elapsed = time.time() - t_start
    print(f"[preprocess_5m] Done. {total_wins} windows in {shard_idx} shards "
          f"({elapsed:.1f}s, {n_err} errors)")


def get_shard_paths(out_dir: Path) -> list[Path]:
    """Return sorted list of shard parquet paths."""
    shard_dir = out_dir / "shards"
    if not shard_dir.exists():
        return []
    return sorted(shard_dir.glob("shard_*.parquet"))


def deserialize_features(features_bytes: bytes) -> np.ndarray:
    """Deserialize float16 bytes -> float32 array of shape [N_STEPS, N_FEATURES]."""
    return np.frombuffer(features_bytes, dtype=np.float16).copy().astype(np.float32).reshape(N_STEPS, N_FEATURES)


def load_shard(shard_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one shard parquet -> (features [N, 300, 40], labels [N], unix_ts [N])."""
    df = pd.read_parquet(shard_path)
    features = np.stack([
        deserialize_features(b) for b in df["features"].tolist()
    ])  # [N, 300, 40]
    labels   = df["label"].values.astype(np.float32)
    unix_ts  = df["unix_ts"].values.astype(np.int64)
    return features, labels, unix_ts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Binance 1h files to 5m parquet shards")
    parser.add_argument("--data-dir", default="E:/btc_binance_1h_ticks/json_data",
                        help="Directory containing btc-updown-1h-*.json files")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: artifacts/binance_5m/)")
    parser.add_argument("--max-files", type=int, default=None,
                        help="Limit number of 1h files to process (for testing)")
    args = parser.parse_args()

    config  = load_config()
    out_dir = Path(args.out_dir) if args.out_dir else config.artifacts_root / "binance_5m"
    data_dir = Path(args.data_dir)

    print(f"[preprocess_5m] data_dir = {data_dir}")
    print(f"[preprocess_5m] out_dir  = {out_dir}")

    preprocess_to_shards(data_dir=data_dir, out_dir=out_dir, max_files=args.max_files)
