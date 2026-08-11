"""
hourly/train_model_b.py — Model B (Polymarket Adaptor) training.

Status: ACTIVE — requires 300+ Polymarket 1h markets (currently ~372).
LOO accuracy gate: 54%. If gate fails, Model A remains sole signal.

Usage:
    python -m NN_Poly_bot.hourly.train_model_b [--artifacts-dir PATH]

Training: Leave-one-out CV on accumulated Polymarket 1h markets.
Deploy gate: only if LOO accuracy > 54% AND >= 300 markets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from NN_Poly_bot.config.env import load_config, Config
from NN_Poly_bot.hourly.model_b import (
    ModelBBundle, MIN_MARKETS_FOR_TRAINING, LOO_ACCURACY_THRESHOLD,
    N_MODEL_B_FEATURES, MODEL_B_FEATURES, extract_poly_ob_features, load_model_b,
    HIDDEN_DIM,
)
from NN_Poly_bot.hourly.inference_1h import load_model_a_bundle
from NN_Poly_bot.hourly.feature_eng_1h import N_STEPS, N_FEATURES
from NN_Poly_bot.hourly.poly_1h_loader import (
    load_poly_1h_ob, load_market_summaries_1h,
    get_all_poly_1h_slugs, poly_1h_slug_to_unix_ts,
)
from NN_Poly_bot.training.loss import fit_platt_scaling


def _collect_model_b_samples(
    config: Config,
    artifacts_dir: Path,
    seq_len: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (X, y) samples for Model B training.

    Uses the precomputed parquet feature store instead of re-loading raw Binance
    JSON files. Binary-search timestamp matching replaces the per-slug full-dir
    scan. All Model A inference is batched into a single forward pass per member.

    Steps:
      1. Index the parquet store as sorted (unix_ts, features) arrays — done once.
      2. For each resolved Poly market: binary-search for the matching Binance hour,
         apply scaler, extract the eval window, collect Poly OB features.
      3. Stack all valid windows into [N, seq_len, N_FEATURES] and run one batched
         forward pass per ensemble member (5 passes total regardless of N).
      4. Assemble X = [embedding(128) | logit,prob,var,snr(4) | ob(8)].
    """
    import torch
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle_a = load_model_a_bundle(artifacts_dir, device=device)

    poly_root      = config.logs_root / "btc_1h_logs"
    full_ticks_dir = poly_root / "full_ticks"
    ob_dir         = poly_root / "order_books"
    summaries      = load_market_summaries_1h(poly_root)
    all_slugs      = get_all_poly_1h_slugs(full_ticks_dir)
    eval_step      = max(seq_len, int(0.25 * N_STEPS))

    # ── 1. Build parquet timestamp index (one load, O(1) per lookup) ──────────
    parquet_path = artifacts_dir / "binance_1h_features.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Feature store not found: {parquet_path}\n"
            "Run: python -m NN_Poly_bot.hourly.preprocess_1h"
        )
    print(f"[train_model_b] Loading feature store from parquet...")
    df_store  = pd.read_parquet(parquet_path, columns=["unix_ts", "features"])
    store_ts  = df_store["unix_ts"].to_numpy(dtype=np.int64)
    store_raw = df_store["features"].tolist()   # list[bytes]
    sort_idx  = np.argsort(store_ts)
    store_ts  = store_ts[sort_idx]
    store_raw = [store_raw[i] for i in sort_idx]
    print(f"[train_model_b] {len(store_ts)} Binance hours indexed.")

    TOLERANCE_S = 3600

    def _lookup_features(slug_ts: int) -> Optional[np.ndarray]:
        idx  = int(np.searchsorted(store_ts, slug_ts))
        best_c, best_diff = None, TOLERANCE_S + 1
        for c in (idx, idx - 1):
            if 0 <= c < len(store_ts):
                diff = abs(int(store_ts[c]) - slug_ts)
                if diff < best_diff:
                    best_diff, best_c = diff, c
        if best_c is None or best_diff > TOLERANCE_S:
            return None
        arr = np.frombuffer(store_raw[best_c], dtype=np.float32).copy()
        return arr.reshape(N_STEPS, N_FEATURES)

    # ── 2. Pass 1: gather valid windows ───────────────────────────────────────
    windows:        list[np.ndarray] = []
    ob_feats_list:  list[np.ndarray] = []
    labels:         list[float]      = []
    n_skipped = 0

    for slug in all_slugs:
        if slug not in summaries:
            continue
        winner = summaries[slug].get("winner", "").lower()
        if winner not in ("yes", "no"):
            continue
        label = 1.0 if winner == "yes" else 0.0

        try:
            slug_ts = poly_1h_slug_to_unix_ts(slug)
            if slug_ts is None:
                n_skipped += 1
                continue

            features = _lookup_features(slug_ts)
            if features is None:
                n_skipped += 1
                continue

            if bundle_a.scaler is not None:
                flat     = features.reshape(-1, N_FEATURES)
                features = bundle_a.scaler.transform(flat).reshape(N_STEPS, N_FEATURES).astype(np.float32)

            win = features[max(0, eval_step - seq_len): eval_step]
            if win.shape[0] < seq_len:
                pad = np.zeros((seq_len - win.shape[0], win.shape[1]), dtype=np.float32)
                win = np.concatenate([pad, win], axis=0)

            ob_records = load_poly_1h_ob(ob_dir, slug)
            ob_feats   = extract_poly_ob_features(ob_records, step=eval_step)

            windows.append(win)
            ob_feats_list.append(ob_feats)
            labels.append(label)
        except Exception as e:
            print(f"  [skip] {slug}: {e}")
            n_skipped += 1
            continue

    if not windows:
        return np.zeros((0, N_MODEL_B_FEATURES), dtype=np.float32), np.zeros(0)

    n = len(windows)
    print(f"[train_model_b] {n} markets collected, {n_skipped} skipped. Batched inference...")

    # ── 3. Pass 2: batched Model A inference (5 passes total, not 5×N) ────────
    x_batch    = torch.as_tensor(np.stack(windows), dtype=torch.float32).to(device)
    all_logits: list[np.ndarray] = []
    all_embs:   list[np.ndarray] = []

    with torch.no_grad():
        for m in bundle_a.models:
            logits = m(x_batch).squeeze(-1).cpu().float().numpy()          # [N]
            embs   = (m.embed(x_batch).cpu().float().numpy()               # [N, HIDDEN_DIM]
                      if hasattr(m, "embed")
                      else np.zeros((n, HIDDEN_DIM), dtype=np.float32))
            all_logits.append(logits)
            all_embs.append(embs)

    logits_stack = np.stack(all_logits)            # [members, N]
    embs_stack   = np.stack(all_embs)              # [members, N, HIDDEN_DIM]
    avg_logits   = logits_stack.mean(axis=0)       # [N]
    avg_embs     = embs_stack.mean(axis=0)         # [N, HIDDEN_DIM]
    variances    = logits_stack.var(axis=0)        # [N]
    snrs         = np.abs(avg_logits) / (logits_stack.std(axis=0) + 1e-6)

    platt_a = max(1.0, bundle_a.platt_a)
    probs   = 1.0 / (1.0 + np.exp(-(avg_logits / platt_a + bundle_a.platt_b)))
    probs   = np.clip(probs, 1e-7, 1.0 - 1e-7)

    # ── 4. Assemble X = [emb(128) | a_feats(4) | ob(8)] ──────────────────────
    a_feats = np.column_stack([avg_logits, probs, variances, snrs]).astype(np.float32)
    ob_arr  = np.stack(ob_feats_list).astype(np.float32)
    X = np.concatenate([avg_embs, a_feats, ob_arr], axis=1).astype(np.float32)
    y = np.array(labels, dtype=np.float32)
    return X, y


def train_model_b(
    config: Config,
    artifacts_dir: Path,
) -> None:
    """Train Model B with LOO-CV. Only runs if enough markets are available."""
    print("[train_model_b] Collecting samples...")
    X, y = _collect_model_b_samples(config, artifacts_dir)
    n = len(X)
    print(f"[train_model_b] {n} samples collected.")

    if n < MIN_MARKETS_FOR_TRAINING:
        print(f"[train_model_b] DEFERRED: only {n} markets < {MIN_MARKETS_FOR_TRAINING} required.")
        print(f"[train_model_b] Train Model B again once more Poly 1h markets are available.")
        return

    # LOO-CV
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("[train_model_b] xgboost not installed. Install with: pip install xgboost")
        return

    print("[train_model_b] Running LOO-CV...")
    loo_preds  = np.zeros(n)
    loo_labels = y.copy()

    for i in range(n):
        mask_val  = np.zeros(n, dtype=bool)
        mask_val[i] = True
        X_tr = X[~mask_val]
        y_tr = y[~mask_val]
        X_va = X[[i]]

        clf = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
        clf.fit(X_tr, y_tr)
        loo_preds[i] = float(clf.predict_proba(X_va)[0, 1])

    loo_acc = float(np.mean((loo_preds > 0.5) == (loo_labels > 0.5)))
    print(f"[train_model_b] LOO accuracy: {loo_acc:.4f} (threshold={LOO_ACCURACY_THRESHOLD})")

    if loo_acc < LOO_ACCURACY_THRESHOLD:
        print(f"[train_model_b] DEPLOY GATE FAILED: LOO acc {loo_acc:.4f} < {LOO_ACCURACY_THRESHOLD}")
        return

    # Train final model on all data
    print("[train_model_b] Training final model on all data...")
    final_clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        use_label_encoder=False,
        eval_metric="logloss",
        verbosity=0,
    )
    final_clf.fit(X, y)

    # Platt calibration using LOO predictions
    import torch
    from NN_Poly_bot.training.loss import fit_platt_scaling
    logits  = np.log(loo_preds / (1.0 - loo_preds + 1e-9) + 1e-9)
    platt   = fit_platt_scaling(
        torch.as_tensor(logits,     dtype=torch.float32),
        torch.as_tensor(loo_labels, dtype=torch.float32),
    )
    print(f"[train_model_b] Platt: a={platt['a']:.4f} b={platt['b']:.4f}")

    # Save
    import joblib
    joblib.dump(final_clf, artifacts_dir / "model_b.pkl")
    with open(artifacts_dir / "model_b_platt.json", "w") as f:
        json.dump(platt, f, indent=2)

    summary = {
        "n_markets":    n,
        "loo_accuracy": loo_acc,
        "platt_a":      platt["a"],
        "platt_b":      platt["b"],
        "status":       "deployed",
    }
    with open(artifacts_dir / "model_b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[train_model_b] Model B saved to {artifacts_dir / 'model_b.pkl'}")
    print(f"[train_model_b] STATUS: DEPLOYED (loo_acc={loo_acc:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", default=None)
    args = parser.parse_args()

    config       = load_config()
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else config.artifacts_root / "hourly"

    train_model_b(config=config, artifacts_dir=artifacts_dir)
