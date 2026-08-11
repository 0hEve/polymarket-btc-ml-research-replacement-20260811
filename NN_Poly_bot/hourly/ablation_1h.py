"""
hourly/ablation_1h.py — Feature ablation test for Model A.

Evaluates the trained ensemble on the test set at step=SEQ_LEN (24 min into hour)
under three feature conditions to determine whether the model's accuracy comes
from price-relative features (momentum persistence) or microstructure/volume.

Conditions:
  1. Full features (all 40)          — baseline
  2. No price-relatives (34 features zeroed: vwap_rel, open_rel, close_rel,
     high_rel, low_rel, btc_delta set to 0.0 post-scaling)
  3. Only price-relatives (34 non-price features zeroed)

Zeroing post-scaling is valid: StandardScaler centers at 0, so 0.0 = training mean.

Usage:
    python -m NN_Poly_bot.hourly.ablation_1h [--parquet PATH] [--artifacts-dir PATH]

Expected:
  - "No price-relatives" drops to ~50-52% if model learned nothing beyond momentum
  - "Only price-relatives" stays at ~68-72% if momentum is the dominant signal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.hourly.feature_eng_1h import FEATURE_COLUMNS, N_STEPS, N_FEATURES
from NN_Poly_bot.hourly.model_a import build_model_a, ENSEMBLE_PLAN
from NN_Poly_bot.hourly.train_model_a import (
    _load_parquet_arrays, _chronological_split, apply_scaler,
    SEQ_LEN, HIDDEN_DIM, DROPOUT,
)


# Price-relative feature names (momentum persistence features)
_PRICE_REL_NAMES = ["vwap_rel", "open_rel", "close_rel", "high_rel", "low_rel", "btc_delta"]
PRICE_REL_IDX    = [FEATURE_COLUMNS.index(c) for c in _PRICE_REL_NAMES]
OTHER_IDX        = [i for i in range(N_FEATURES) if i not in PRICE_REL_IDX]


def _load_ensemble_and_platt(artifacts_dir: Path, device: torch.device):
    platt   = json.loads((artifacts_dir / "model_a_platt.json").read_text())
    platt_a = max(1.0, float(platt["a"]))
    platt_b = float(platt["b"])

    members = []
    for i, plan in enumerate(ENSEMBLE_PLAN):
        model = build_model_a(arch=plan["arch"], input_dim=N_FEATURES,
                              hidden_dim=HIDDEN_DIM, dropout=DROPOUT)
        ckpt  = artifacts_dir / f"model_a_member_{i}.pt"
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.to(device).eval()
        members.append(model)

    return members, platt_a, platt_b


def _predict_batch(members, platt_a: float, platt_b: float,
                   windows: np.ndarray, device: torch.device) -> np.ndarray:
    """Run ensemble inference on a batch of windows. Returns probabilities [N]."""
    x = torch.as_tensor(windows, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = torch.stack([m(x).squeeze(-1) for m in members], dim=0)  # [M, N]
    avg_lgt = logits.mean(dim=0)  # [N] — average logits first, then sigmoid
    probs   = torch.sigmoid(avg_lgt / platt_a + platt_b)
    return probs.cpu().numpy()


def run_ablation(
    parquet_path: Path,
    artifacts_dir: Path,
    eval_step: int = SEQ_LEN,
    verbose: bool = True,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    features, labels, unix_ts = _load_parquet_arrays(parquet_path)
    splits  = _chronological_split(len(features))
    test_idx = splits["test"]

    f_test = features[test_idx]  # [N_test, 120, 40]
    l_test = labels[test_idx]    # [N_test]

    import joblib
    scaler_path = artifacts_dir / "model_a_scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    scaler = joblib.load(scaler_path)
    f_test_scaled = apply_scaler(f_test, scaler)  # [N_test, 120, 40]

    members, platt_a, platt_b = _load_ensemble_and_platt(artifacts_dir, device)

    # Build windows at eval_step for all test markets
    step = min(eval_step, N_STEPS - 1)
    n    = len(f_test_scaled)

    windows_full = np.zeros((n, SEQ_LEN, N_FEATURES), dtype=np.float32)
    for h in range(n):
        win = f_test_scaled[h, max(0, step - SEQ_LEN): step]
        if win.shape[0] < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - win.shape[0], N_FEATURES), dtype=np.float32)
            win = np.concatenate([pad, win], axis=0)
        windows_full[h] = win

    true_labels = (l_test > 0.5)

    results = {}
    conditions = [
        ("full_features",        None,          None),
        ("no_price_relatives",   PRICE_REL_IDX, None),
        ("only_price_relatives", None,          PRICE_REL_IDX),
    ]

    for name, zero_idx, keep_idx in conditions:
        windows = windows_full.copy()

        if zero_idx is not None:
            windows[:, :, zero_idx] = 0.0

        if keep_idx is not None:
            # Zero everything EXCEPT keep_idx
            all_idx  = list(range(N_FEATURES))
            zero_all = [i for i in all_idx if i not in keep_idx]
            windows[:, :, zero_all] = 0.0

        probs = _predict_batch(members, platt_a, platt_b, windows, device)
        preds = probs > 0.5
        acc   = float(np.mean(preds == true_labels))
        results[name] = {"accuracy": acc, "n": n}

        if verbose:
            print(f"  [{name}]  acc={acc:.4f}  n={n}")

    if verbose:
        full_acc   = results["full_features"]["accuracy"]
        nopr_acc   = results["no_price_relatives"]["accuracy"]
        onlypr_acc = results["only_price_relatives"]["accuracy"]
        print(f"\n  Price-relative features:   indices {PRICE_REL_IDX}")
        print(f"    Names: {_PRICE_REL_NAMES}")
        print(f"\n  Full features accuracy:          {full_acc:.4f}")
        print(f"  No price-relatives accuracy:     {nopr_acc:.4f}  "
              f"({'signals from non-price features' if nopr_acc > 0.52 else 'collapses to noise -- model learned only momentum'})")
        print(f"  Only price-relatives accuracy:   {onlypr_acc:.4f}  "
              f"({'momentum IS the main signal' if onlypr_acc > 0.55 else 'price-relatives alone are weak'})")

        if nopr_acc < 0.52:
            print("\n  CONCLUSION: Model A has no independent microstructure edge.")
            print("              Agreement filter (Phase 3) is the correct fix.")
        else:
            print(f"\n  CONCLUSION: Model has +{nopr_acc - 0.50:.3f} edge from non-price features.")
            print("              Consider retraining without price-relative features for cleaner signal.")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feature ablation test for Model A")
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--artifacts-dir", default=None)
    args = parser.parse_args()

    config = load_config()
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else config.artifacts_root / "hourly"
    parquet_path  = Path(args.parquet) if args.parquet else artifacts_dir / "binance_1h_features.parquet"

    if not parquet_path.exists():
        print(f"[ablation_1h] Parquet not found: {parquet_path}")
        print("Run: python -m NN_Poly_bot.hourly.preprocess_1h first.")
        raise SystemExit(1)

    if not artifacts_dir.exists():
        print(f"[ablation_1h] Artifacts not found: {artifacts_dir}")
        print("Run: python -m NN_Poly_bot.hourly.train_model_a first.")
        raise SystemExit(1)

    print(f"[ablation_1h] Parquet:   {parquet_path}")
    print(f"[ablation_1h] Artifacts: {artifacts_dir}")
    print(f"[ablation_1h] Eval step: {SEQ_LEN} ({SEQ_LEN * 30 // 60} min into hour)")
    print()

    results = run_ablation(parquet_path, artifacts_dir, eval_step=SEQ_LEN)

    print("\n=== Ablation Summary ===")
    for name, r in results.items():
        print(f"  {name:35s}  acc={r['accuracy']:.4f}  n={r['n']}")
