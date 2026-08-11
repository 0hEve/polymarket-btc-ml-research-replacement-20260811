"""
hourly/walk_forward_1h.py — Temporal stability check for trained Model A.

Does NOT re-train. Loads existing artifacts and evaluates on 5 chronological
windows of the held-out test set, checking if the edge holds across time.

Usage:
    python -m NN_Poly_bot.hourly.walk_forward_1h [--parquet PATH] [--artifacts-dir PATH]
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.hourly.feature_eng_1h import N_STEPS, N_FEATURES
from NN_Poly_bot.hourly.model_a import build_model_a, ENSEMBLE_PLAN
from NN_Poly_bot.hourly.train_model_a import (
    _chronological_split, apply_scaler, SEQ_LEN, HIDDEN_DIM, DROPOUT,
)

N_WINDOWS   = 5
CHECKPOINTS = [0.10, 0.25, 0.50, 0.75]


def _load_parquet_arrays(parquet_path: Path):
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    df = df.sort_values("unix_ts").reset_index(drop=True)

    def _deser(b: bytes) -> np.ndarray:
        return np.frombuffer(b, dtype=np.float32).reshape(N_STEPS, N_FEATURES)

    features = np.stack(df["features"].apply(_deser).values)
    labels   = df["label"].values.astype(np.float32)
    return features, labels


def _load_ensemble(artifacts_dir: Path, device: torch.device):
    """Load all trained members + Platt params. No training."""
    platt   = json.loads((artifacts_dir / "model_a_platt.json").read_text())
    platt_a = max(1.0, float(platt["a"]))
    platt_b = float(platt["b"])

    members = []
    for i, plan in enumerate(ENSEMBLE_PLAN):
        model = build_model_a(
            arch=plan["arch"], input_dim=N_FEATURES,
            hidden_dim=HIDDEN_DIM, dropout=DROPOUT,
        )
        ckpt = artifacts_dir / f"model_a_member_{i}.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device).eval()
        members.append(model)

    return members, platt_a, platt_b


def _predict_at_step(
    members: list,
    features: np.ndarray,  # [N, N_STEPS, N_FEATURES]
    step: int,
    platt_a: float,
    platt_b: float,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Return calibrated probabilities for all N hours evaluated at given step."""
    wins = []
    for h in range(len(features)):
        win = features[h, max(0, step - SEQ_LEN): step]
        if win.shape[0] < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - win.shape[0], win.shape[1]), dtype=np.float32)
            win = np.concatenate([pad, win], axis=0)
        wins.append(win)

    all_probs = []
    for start in range(0, len(wins), batch_size):
        x = torch.as_tensor(
            np.stack(wins[start: start + batch_size]), dtype=torch.float32
        ).to(device)
        with torch.no_grad():
            avg_logit = np.mean(
                [m(x).squeeze(-1).cpu().numpy() for m in members], axis=0
            )
        probs = 1.0 / (1.0 + np.exp(-(avg_logit / platt_a + platt_b)))
        all_probs.append(probs)

    return np.concatenate(all_probs)


def run_walk_forward(parquet_path: Path, artifacts_dir: Path, out_dir: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[walk_forward_1h] device={device}")

    required = ["model_a_platt.json", "model_a_scaler.pkl"] + \
               [f"model_a_member_{i}.pt" for i in range(len(ENSEMBLE_PLAN))]
    missing  = [f for f in required if not (artifacts_dir / f).exists()]
    if missing:
        print(f"[walk_forward_1h] Missing artifacts: {missing}")
        print("Run train_model_a first.")
        raise SystemExit(1)

    print(f"[walk_forward_1h] Loading parquet: {parquet_path}")
    features, labels = _load_parquet_arrays(parquet_path)
    n = len(features)
    print(f"[walk_forward_1h] {n} hours loaded.")

    # Replicate the exact same test split as train_model_a — never touches train/val
    splits   = _chronological_split(n)
    test_idx = splits["test"]
    print(f"[walk_forward_1h] Test set: {len(test_idx)} hours "
          f"(indices {test_idx[0]}..{test_idx[-1]}) — train/val untouched")

    scaler = joblib.load(artifacts_dir / "model_a_scaler.pkl")
    f_test = apply_scaler(features[test_idx], scaler)
    l_test = labels[test_idx]

    members, platt_a, platt_b = _load_ensemble(artifacts_dir, device)
    print(f"[walk_forward_1h] Loaded {len(members)} members. "
          f"Platt: a={platt_a:.4f} b={platt_b:.4f}\n")

    # Divide test set into N_WINDOWS chronological slices
    chunk       = len(test_idx) // N_WINDOWS
    all_results = []

    print(f"  Evaluating {N_WINDOWS} temporal windows of the test set:")
    print(f"  {'Win':>4}  {'Hours':>6}  " +
          "  ".join(f"acc@{int(f*100)}%" for f in CHECKPOINTS))
    print("  " + "-" * 54)

    for w in range(N_WINDOWS):
        ws    = w * chunk
        we    = ws + chunk if w < N_WINDOWS - 1 else len(test_idx)
        f_win = f_test[ws:we]
        l_win = l_test[ws:we]

        row   = {"window": w + 1, "n_hours": int(we - ws), "checkpoints": {}}
        accs  = []
        for frac in CHECKPOINTS:
            step  = min(int(frac * N_STEPS), N_STEPS - 1)
            probs = _predict_at_step(members, f_win, step, platt_a, platt_b, device)
            acc   = float(np.mean((probs > 0.5) == (l_win > 0.5)))
            row["checkpoints"][f"{int(frac*100)}pct"] = round(acc, 4)
            accs.append(acc)

        all_results.append(row)
        acc_str = "  ".join(f"{a:.4f}" for a in accs)
        print(f"  {w+1:>4}  {row['n_hours']:>6}  {acc_str}")

    # Summary
    print("\n  Summary (mean across windows):")
    print(f"  {'Checkpoint':>12}  {'Mean':>7}  {'Min':>7}  {'Max':>7}  {'Edge?':>8}")
    print("  " + "-" * 52)
    for frac in CHECKPOINTS:
        key  = f"{int(frac*100)}pct"
        vals = [r["checkpoints"][key] for r in all_results]
        mean_acc = float(np.mean(vals))
        status   = "YES" if mean_acc >= 0.52 else "no"
        print(f"  {int(frac*100)}% of hour  "
              f"  {mean_acc:.4f}  {min(vals):.4f}  {max(vals):.4f}  {status:>8}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "walk_forward_results.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[walk_forward_1h] Results saved to {out_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",       default=None)
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--out-dir",       default=None)
    args = parser.parse_args()

    config        = load_config()
    parquet       = Path(args.parquet)        if args.parquet        else config.artifacts_root / "hourly" / "binance_1h_features.parquet"
    artifacts_dir = Path(args.artifacts_dir)  if args.artifacts_dir  else config.artifacts_root / "hourly"
    out_dir       = Path(args.out_dir)        if args.out_dir        else config.artifacts_root / "hourly" / "walk_forward"

    if not parquet.exists():
        print(f"[walk_forward_1h] Parquet not found: {parquet}")
        raise SystemExit(1)

    run_walk_forward(parquet_path=parquet, artifacts_dir=artifacts_dir, out_dir=out_dir)
