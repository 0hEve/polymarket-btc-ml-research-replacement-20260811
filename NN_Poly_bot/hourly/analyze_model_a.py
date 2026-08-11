"""
hourly/analyze_model_a.py — Comprehensive accuracy and edge analysis for Model A.

Loads existing trained artifacts (no retraining). Evaluates on the held-out
test set only. Reports:
  - Accuracy at every 3 minutes through the hour
  - Calibration quality at the 15-min mark
  - Confidence distribution (how often the model is decisive vs. uncertain)
  - Clear PASS/FAIL verdict on whether there is a real edge

Usage:
    python -m NN_Poly_bot.hourly.analyze_model_a [--parquet PATH] [--artifacts-dir PATH]

Output:
    Full report printed to console.
    Saves analysis_results.json to the artifacts directory.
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

STEP_STRIDE = 6   # evaluate every 6 steps = every 3 minutes
EDGE_THRESH = 0.52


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
    """Load all trained members and Platt params. No training."""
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
    """Calibrated probabilities for all N hours evaluated at given step."""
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


def _calibration_table(probs: np.ndarray, labels: np.ndarray, n_bins: int = 5) -> list[dict]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        mean_conf = float(probs[mask].mean())
        mean_out  = float(labels[mask].mean())
        rows.append({
            "bin":             f"{bins[i]:.1f}-{bins[i+1]:.1f}",
            "n":               int(mask.sum()),
            "mean_confidence": round(mean_conf, 3),
            "mean_outcome":    round(mean_out, 3),
            "error":           round(abs(mean_conf - mean_out), 3),
        })
    return rows


def run_analysis(parquet_path: Path, artifacts_dir: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    required = ["model_a_platt.json", "model_a_scaler.pkl"] + \
               [f"model_a_member_{i}.pt" for i in range(len(ENSEMBLE_PLAN))]
    missing  = [f for f in required if not (artifacts_dir / f).exists()]
    if missing:
        print(f"[analyze_model_a] Missing artifacts: {missing}")
        print("Run train_model_a first.")
        raise SystemExit(1)

    print("[analyze_model_a] Loading parquet...")
    features, labels = _load_parquet_arrays(parquet_path)
    n      = len(features)
    splits = _chronological_split(n)

    # Use only the true held-out test set
    test_idx = splits["test"]
    print(f"[analyze_model_a] Test set: {len(test_idx)} hours "
          f"(indices {test_idx[0]}..{test_idx[-1]}) — never seen during training")
    print(f"[analyze_model_a] Label distribution: "
          f"{labels[test_idx].mean():.3f} (0=down, 1=up)\n")

    scaler = joblib.load(artifacts_dir / "model_a_scaler.pkl")
    f_test = apply_scaler(features[test_idx], scaler)
    l_test = labels[test_idx]

    members, platt_a, platt_b = _load_ensemble(artifacts_dir, device)
    print(f"[analyze_model_a] Loaded {len(members)}-member ensemble. "
          f"Platt: a={platt_a:.4f} b={platt_b:.4f}")

    # ── Accuracy curve (every STEP_STRIDE steps through the hour) ────────────
    print("\n[analyze_model_a] Computing accuracy curve...")
    steps_to_eval  = list(range(SEQ_LEN, N_STEPS, STEP_STRIDE))
    if steps_to_eval[-1] != N_STEPS - 1:
        steps_to_eval.append(N_STEPS - 1)

    key_steps = {min(max(int(f * N_STEPS), SEQ_LEN), N_STEPS - 1)
                 for f in [0.10, 0.25, 0.50, 0.75]}

    accuracy_curve = []
    for step in steps_to_eval:
        probs = _predict_at_step(members, f_test, step, platt_a, platt_b, device)
        preds = probs > 0.5
        trues = l_test > 0.5
        acc   = float(np.mean(preds == trues))
        accuracy_curve.append({
            "step":    step,
            "minutes": round(step * 0.5, 1),
            "acc":     round(acc, 4),
        })

    # ── Print accuracy table ──────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"  ACCURACY BY TIMESTEP  (n={len(test_idx)} held-out hours)")
    print("=" * 62)
    print(f"  {'Min':>6}  {'Step':>5}  {'Accuracy':>10}  {'Edge?':>7}  {'':>4}")
    print("  " + "-" * 48)
    for row in accuracy_curve:
        edge    = "YES" if row["acc"] >= EDGE_THRESH else "---"
        marker  = " <--" if row["step"] in key_steps else ""
        print(f"  {row['minutes']:>6.1f}  {row['step']:>5}  "
              f"{row['acc']:>10.4f}  {edge:>7}{marker}")
    print("=" * 62)

    # ── Calibration at 15-min mark (25% of hour) ─────────────────────────────
    step_25   = min(max(int(0.25 * N_STEPS), SEQ_LEN), N_STEPS - 1)
    probs_25  = _predict_at_step(members, f_test, step_25, platt_a, platt_b, device)
    cal_rows  = _calibration_table(probs_25, l_test)

    print(f"\n  CALIBRATION AT ~15 MIN (step {step_25})")
    print(f"  Checks whether predicted probabilities match actual outcomes.")
    print(f"  Good calibration: error column should be close to 0.00")
    print("  " + "-" * 58)
    print(f"  {'Conf bin':>12}  {'N':>6}  {'Pred prob':>10}  {'Actual':>8}  {'Error':>7}")
    for row in cal_rows:
        print(f"  {row['bin']:>12}  {row['n']:>6}  "
              f"{row['mean_confidence']:>10.3f}  {row['mean_outcome']:>8.3f}  "
              f"{row['error']:>7.3f}")

    # ── Confidence distribution ───────────────────────────────────────────────
    print(f"\n  CONFIDENCE DISTRIBUTION AT ~15 MIN")
    print(f"  How often is the model decisive (far from 0.5) vs. uncertain?")
    print(f"  High-confidence predictions with good accuracy = real edge.")
    print("  " + "-" * 58)
    conf_bins = [(0.0, 0.3), (0.3, 0.4), (0.4, 0.45), (0.45, 0.55),
                 (0.55, 0.6), (0.6, 0.7), (0.7, 1.0)]
    conf_dist = []
    for lo, hi in conf_bins:
        mask  = (probs_25 >= lo) & (probs_25 < hi)
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        acc_bin = float(np.mean((probs_25[mask] > 0.5) == (l_test[mask] > 0.5)))
        pct     = 100.0 * n_bin / len(probs_25)
        label   = "uncertain" if lo >= 0.45 and hi <= 0.55 else \
                  ("strong YES" if lo >= 0.7 else ("strong NO" if hi <= 0.3 else ""))
        print(f"  {lo:.2f}-{hi:.2f}:  {n_bin:>5} hrs  ({pct:>5.1f}%)  "
              f"acc={acc_bin:.4f}  {label}")
        conf_dist.append({"range": f"{lo:.2f}-{hi:.2f}", "n": n_bin,
                          "pct": round(pct, 2), "acc": round(acc_bin, 4)})

    uncertain_pct = 100.0 * int(((probs_25 >= 0.45) & (probs_25 < 0.55)).sum()) / len(probs_25)
    print(f"\n  Uncertain predictions (0.45-0.55): {uncertain_pct:.1f}% of hours")

    # ── Verdict ───────────────────────────────────────────────────────────────
    best_row       = max(accuracy_curve, key=lambda r: r["acc"])
    acc_25_row     = next((r for r in accuracy_curve if r["step"] == step_25), None)
    acc_25         = acc_25_row["acc"] if acc_25_row else 0.0
    n_steps_edge   = sum(1 for r in accuracy_curve if r["acc"] >= EDGE_THRESH)
    mean_cal_error = float(np.mean([row["error"] for row in cal_rows])) if cal_rows else 1.0

    print("\n" + "=" * 62)
    print("  VERDICT")
    print("=" * 62)
    print(f"  Best accuracy:         {best_row['acc']:.4f}  "
          f"at {best_row['minutes']:.1f} min (step {best_row['step']})")
    print(f"  Accuracy at 15 min:    {acc_25:.4f}  "
          f"{'PASS (>=52%)' if acc_25 >= EDGE_THRESH else 'FAIL (<52%)'}")
    print(f"  Steps with edge:       {n_steps_edge}/{len(accuracy_curve)}")
    print(f"  Mean calibration err:  {mean_cal_error:.3f}  "
          f"{'good' if mean_cal_error < 0.05 else 'moderate' if mean_cal_error < 0.10 else 'poor'}")
    print(f"  Uncertain predictions: {uncertain_pct:.1f}%")
    print()

    if acc_25 >= EDGE_THRESH and n_steps_edge >= 3:
        print("  -> READY: Model has a consistent edge. Integrate into Polymarket trading.")
    elif acc_25 >= EDGE_THRESH or n_steps_edge >= 2:
        print("  -> MARGINAL: Some edge detected. Consider more data or hyperparameter tuning.")
    else:
        print("  -> NOT READY: No meaningful edge. Do not integrate yet.")
    print("=" * 62)

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "n_test_hours":       len(test_idx),
        "n_ensemble_members": len(members),
        "platt_a":            platt_a,
        "platt_b":            platt_b,
        "accuracy_curve":     accuracy_curve,
        "calibration_at_15min": cal_rows,
        "confidence_distribution": conf_dist,
        "summary": {
            "best_acc":          best_row["acc"],
            "best_acc_minutes":  best_row["minutes"],
            "acc_at_15min":      acc_25,
            "n_steps_with_edge": n_steps_edge,
            "mean_cal_error":    round(mean_cal_error, 4),
            "uncertain_pct":     round(uncertain_pct, 2),
        },
    }
    out_path = artifacts_dir / "analysis_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[analyze_model_a] Results saved to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",       default=None)
    parser.add_argument("--artifacts-dir", default=None)
    args = parser.parse_args()

    config        = load_config()
    parquet       = Path(args.parquet)       if args.parquet       else config.artifacts_root / "hourly" / "binance_1h_features.parquet"
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else config.artifacts_root / "hourly"

    if not parquet.exists():
        print(f"[analyze_model_a] Parquet not found: {parquet}")
        raise SystemExit(1)

    run_analysis(parquet_path=parquet, artifacts_dir=artifacts_dir)
