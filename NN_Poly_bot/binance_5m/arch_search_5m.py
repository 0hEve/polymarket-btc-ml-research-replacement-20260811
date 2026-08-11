"""
binance_5m/arch_search_5m.py — NAS-lite architecture search for Binance 5m Model A.

Trains each candidate architecture on a small shard subset to quickly compare
convergence trajectories before committing to a full 6-12h training run.

Usage:
    python -m NN_Poly_bot.binance_5m.arch_search_5m
    python -m NN_Poly_bot.binance_5m.arch_search_5m --search-shards 20 --search-epochs 20

Results are printed as a sorted table and saved to artifacts/binance_5m/arch_search_results.json.
Each run overwrites the previous results file.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.hourly.model_a import build_model_a
from NN_Poly_bot.binance_5m.preprocess_5m import get_shard_paths
from NN_Poly_bot.binance_5m.feature_eng_5m import N_STEPS, N_FEATURES
from NN_Poly_bot.binance_5m.train_model_a_5m import (
    DROPOUT, BATCH_SIZE, LR, WEIGHT_DECAY, PATIENCE, OVERFIT_WINDOW,
    _shard_split, fit_scaler_from_shards,
    train_single_member, eval_on_shards,
)

# ── Search config ─────────────────────────────────────────────────────────────

SEARCH_SHARDS  = 15    # train shards used per candidate (~150k windows)
SEARCH_EPOCHS  = 15    # epochs per candidate — enough to see convergence trajectory
SEARCH_BATCH   = 512
SEARCH_SEED    = 42

SEARCH_GRID: list[dict] = [
    {"name": "A_baseline",   "hidden_dim": 128, "arch": "tcn_transformer"},
    {"name": "B_wider",      "hidden_dim": 192, "arch": "tcn_transformer"},
    {"name": "C_wider_deep", "hidden_dim": 192, "arch": "tcn_transformer", "transformer_layers": 3},
    {"name": "D_wide256",    "hidden_dim": 256, "arch": "tcn_transformer"},
    {"name": "E_deeper",     "hidden_dim": 128, "arch": "tcn_transformer", "transformer_layers": 3},
]


# ── Main ──────────────────────────────────────────────────────────────────────

def run_arch_search(
    out_dir: Path,
    search_shards: int = SEARCH_SHARDS,
    search_epochs: int = SEARCH_EPOCHS,
    batch_size: int = SEARCH_BATCH,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[arch_search_5m] device={device}, shards={search_shards}, epochs={search_epochs}")

    # ── Load all shards and split ─────────────────────────────────────────
    all_shards = get_shard_paths(out_dir)
    if not all_shards:
        raise FileNotFoundError(
            f"No shards found in {out_dir / 'shards'}. "
            "Run: python -m NN_Poly_bot.binance_5m.preprocess_5m first."
        )
    print(f"[arch_search_5m] {len(all_shards)} shards total")

    splits = _shard_split(all_shards)
    # Use only first N train shards for speed
    train_shards = splits["train"][:search_shards]
    val_shards   = splits["val"]
    print(f"[arch_search_5m] using {len(train_shards)} train shards, "
          f"{len(val_shards)} val shards")

    # ── Fit scaler on search train shards ─────────────────────────────────
    print("[arch_search_5m] Fitting scaler...")
    scaler = fit_scaler_from_shards(train_shards, n_shards=len(train_shards))

    # ── Run grid ──────────────────────────────────────────────────────────
    results: list[dict] = []

    for entry in SEARCH_GRID:
        name       = entry["name"]
        arch       = entry["arch"]
        hidden_dim = entry["hidden_dim"]
        extra_kw   = {k: v for k, v in entry.items()
                      if k not in ("name", "arch", "hidden_dim")}

        print(f"\n[arch_search_5m] --- {name}: arch={arch} hidden={hidden_dim} extra={extra_kw}")

        # Temp checkpoint paths — cleaned up by train_single_member on success
        out_path       = out_dir / f"_search_{name}.pt"
        ckpt_path_epoch = out_dir / f"_search_{name}_ckpt.pt"

        torch.manual_seed(SEARCH_SEED)
        np.random.seed(SEARCH_SEED)
        random.seed(SEARCH_SEED)

        model = build_model_a(
            arch=arch, input_dim=N_FEATURES,
            hidden_dim=hidden_dim, dropout=DROPOUT,
            **extra_kw,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  params={n_params:,}")

        t0 = time.time()
        best_val = train_single_member(
            model=model,
            train_shards=train_shards,
            val_shards=val_shards,
            scaler=scaler,
            device=device,
            out_path=out_path,
            ckpt_path_epoch=ckpt_path_epoch,
            seed=SEARCH_SEED,
            max_epochs=search_epochs,
            batch_size=batch_size,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            patience=min(PATIENCE, search_epochs),  # don't wait longer than run
        )
        elapsed = time.time() - t0

        # Clean up temp model file
        if out_path.exists():
            out_path.unlink()

        results.append({
            "name":       name,
            "arch":       arch,
            "hidden_dim": hidden_dim,
            "extra":      extra_kw,
            "n_params":   n_params,
            "best_val":   round(best_val, 6),
            "elapsed_s":  round(elapsed, 1),
        })
        print(f"  {name}: best_val={best_val:.6f} ({elapsed:.1f}s, {n_params:,} params)")

    # ── Print sorted table ────────────────────────────────────────────────
    results.sort(key=lambda r: r["best_val"])
    print("\n" + "=" * 70)
    print(f"{'Rank':<5} {'Name':<18} {'hidden':<8} {'params':<12} {'best_val':<12} {'time(s)'}")
    print("-" * 70)
    for rank, r in enumerate(results, 1):
        extra_str = ", ".join(f"{k}={v}" for k, v in r["extra"].items())
        label = r["name"] + (f" ({extra_str})" if extra_str else "")
        print(f"{rank:<5} {label:<18} {r['hidden_dim']:<8} {r['n_params']:<12,} "
              f"{r['best_val']:<12.6f} {r['elapsed_s']}")
    print("=" * 70)
    print(f"Best: {results[0]['name']} (val={results[0]['best_val']:.6f})")

    # ── Save results ──────────────────────────────────────────────────────
    results_path = out_dir / "arch_search_results.json"
    with open(results_path, "w") as f:
        json.dump({"search_shards": search_shards, "search_epochs": search_epochs,
                   "results": results}, f, indent=2)
    print(f"\n[arch_search_5m] Results saved: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NAS-lite architecture search for Binance 5m Model A")
    parser.add_argument("--out-dir", default=None,
                        help="Artifacts directory (default: artifacts/binance_5m/)")
    parser.add_argument("--search-shards", type=int, default=SEARCH_SHARDS,
                        help=f"Number of train shards per candidate (default: {SEARCH_SHARDS})")
    parser.add_argument("--search-epochs", type=int, default=SEARCH_EPOCHS,
                        help=f"Epochs per candidate (default: {SEARCH_EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=SEARCH_BATCH)
    args = parser.parse_args()

    config  = load_config()
    out_dir = Path(args.out_dir) if args.out_dir else config.artifacts_root / "binance_5m"

    run_arch_search(
        out_dir=out_dir,
        search_shards=args.search_shards,
        search_epochs=args.search_epochs,
        batch_size=args.batch_size,
    )
