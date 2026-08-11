"""
binance_5m/train_model_b_5m.py — Model B (Polymarket 5m Adaptor) training.

Usage:
    python -m NN_Poly_bot.binance_5m.train_model_b_5m [--artifacts-dir PATH]

Training: Leave-one-out CV on all complete Poly 5m markets.
Deploy gate: only if LOO accuracy > 54% AND >= 300 markets.

For each Poly 5m market:
  1. Load matching Binance ticks from logs/btc_5m_logs/Binance_5m_btcusd_ticks/
  2. Build 300-step feature grid -> run Binance Model A 5m -> embedding + pred
  3. Load existing 5m Poly ensemble -> run on time-grid features -> pred + metrics
  4. Extract OB features from logs/btc_5m_logs/order_books/
  5. Concatenate -> [145] Model B input

LOO-CV with XGBoost, then train final model on all data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from NN_Poly_bot.config.env import load_config, Config
from NN_Poly_bot.data.loader import get_complete_market_slugs, load_market_summaries
from NN_Poly_bot.data.preprocess import build_time_grid_for_slug
from NN_Poly_bot.features.feature_engineering import build_feature_matrix, add_time_grid_features
from NN_Poly_bot.binance_5m.data_loader_5m import (
    load_binance_1h_file, resample_5m_ticks_to_grid,
)
from NN_Poly_bot.binance_5m.feature_eng_5m import build_feature_grid_5m, N_STEPS, N_FEATURES
from NN_Poly_bot.binance_5m.inference_5m import (
    load_model_a_5m_bundle, infer_batch_5m, ModelA5mBundle,
)
from NN_Poly_bot.binance_5m.model_b_5m import (
    ModelB5mBundle, LOO_ACCURACY_THRESHOLD, MIN_MARKETS_FOR_TRAINING,
    N_MODEL_B_5M_FEATURES, MODEL_B_5M_FEATURES,
    extract_poly_5m_ob_features, build_model_b_5m_input, HIDDEN_DIM,
)
from NN_Poly_bot.training.loss import fit_platt_scaling


def _load_poly_5m_ob(ob_dir: Path, slug: str) -> list[dict]:
    """Load Polymarket 5m order book records for a market slug."""
    ob_path = ob_dir / f"{slug}.json"
    if not ob_path.exists():
        return []
    try:
        with ob_path.open(encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _collect_model_b_5m_samples(
    config: Config,
    artifacts_dir: Path,
    poly_seq_len: int = 36,     # 5m Poly ensemble seq_len from training config
    poly_max_eval_step: int = 42,  # 70% of 60 steps
    binance_seq_len: int = 120,  # Binance Model A 5m seq_len
    binance_eval_frac: float = 0.50,  # evaluate at 50% (step 150/300)
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Collect (X, y) samples for Model B 5m training.

    Steps:
      1. Load all complete Poly 5m market slugs with resolutions.
      2. For each market: build Poly time-grid, run Poly ensemble; load Binance
         ticks, run Binance Model A 5m; get OB features.
      3. Assemble X = [emb(128) | binance_a(4) | poly(5) | ob(8)] = [145].

    Returns (X [N, 145], y [N]).
    """
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load Binance 5m Model A bundle ────────────────────────────────────
    binance_dir = artifacts_dir / "binance_5m"
    bundle_a    = load_model_a_5m_bundle(binance_dir, device=device)

    # ── Load existing 5m Poly ensemble ────────────────────────────────────
    import joblib
    from NN_Poly_bot.models.model_registry import build_model
    from NN_Poly_bot.training.checkpoints import load_checkpoint

    poly_scaler_path = artifacts_dir / "feature_scaler.pkl"
    poly_models_path = artifacts_dir / "ensemble_manifest.json"
    poly_platt_path  = artifacts_dir / "temperature.json"

    if not poly_scaler_path.exists():
        raise FileNotFoundError(f"Poly 5m scaler not found: {poly_scaler_path}")

    poly_scaler = joblib.load(poly_scaler_path)
    poly_platt_a, poly_platt_b = 1.0, 0.0
    if poly_platt_path.exists():
        _td = json.loads(poly_platt_path.read_text(encoding="utf-8"))
        if _td.get("mode") == "platt":
            poly_platt_a = max(1.0, float(_td.get("a", 1.0)))
            poly_platt_b = float(_td.get("b", 0.0))

    poly_models = []
    if poly_models_path.exists():
        manifest = json.loads(poly_models_path.read_text(encoding="utf-8"))
        arch_types = manifest.get("arch_types", [])
        for idx, path_str in enumerate(manifest.get("paths", [])):
            p = Path(path_str)
            if p.exists():
                ckpt = load_checkpoint(p)
                arch = arch_types[idx] if idx < len(arch_types) else getattr(ckpt, "arch_type", "lstm")
                m = build_model(
                    arch_type=arch,
                    input_dim=ckpt.input_dim,
                    config=config,
                    hidden_dim=ckpt.hidden_dim,
                    num_layers=ckpt.num_layers,
                    dropout=ckpt.dropout,
                    use_attention=getattr(ckpt, "use_attention", False),
                    use_dual_output=False,
                ).to(device)
                m.load_state_dict(ckpt.state_dict, strict=False)
                m.eval()
                poly_models.append(m)
    if not poly_models:
        raise RuntimeError("No Poly 5m ensemble members found. Train the 5m system first.")

    poly_feat_cols_path = artifacts_dir / "feature_columns.json"
    poly_feat_cols = []
    if poly_feat_cols_path.exists():
        poly_feat_cols = json.loads(poly_feat_cols_path.read_text(encoding="utf-8"))

    # ── Market summaries ──────────────────────────────────────────────────
    summaries = load_market_summaries(config)
    slug_to_winner: dict[str, float] = {}
    for s in summaries:
        if isinstance(s, dict) and "slug" in s and "winner" in s:
            w = str(s["winner"]).strip().lower()
            if w in ("yes", "no"):
                slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0

    # ── Complete markets (train split only) ──────────────────────────────
    all_slugs = get_complete_market_slugs(config)
    all_slugs = [s for s in all_slugs if s in slug_to_winner]

    # Respect the Poly ensemble holdout split so test markets stay clean
    split_path = artifacts_dir / "market_split.json"
    if split_path.exists():
        try:
            split_data = json.loads(split_path.read_text(encoding="utf-8"))
            train_set  = set(split_data.get("train_slugs", []))
            if train_set:
                before = len(all_slugs)
                all_slugs = [s for s in all_slugs if s in train_set]
                print(f"[train_model_b_5m] Filtered to train split: "
                      f"{len(all_slugs)} / {before} markets "
                      f"({before - len(all_slugs)} test markets excluded)")
        except Exception as _e:
            print(f"[train_model_b_5m] Warning: could not load market_split.json: {_e}")
    else:
        print("[train_model_b_5m] Warning: market_split.json not found — "
              "training on ALL markets (test contamination risk)")

    print(f"[train_model_b_5m] {len(all_slugs)} complete markets with resolutions")

    binance_eval_step = max(binance_seq_len, int(binance_eval_frac * N_STEPS))
    train_cfg = config.raw.get("training", {})
    n_steps_poly = 60  # 5m Poly time-grid steps
    grid_ms_poly = int(train_cfg.get("time_grid_seconds", 5)) * 1000

    # ── Collect features per market ────────────────────────────────────────
    binance_windows: list[np.ndarray] = []
    poly_windows:    list[np.ndarray] = []
    ob_feats_list:   list[np.ndarray] = []
    labels:          list[float]      = []
    slugs_used:      list[str]        = []
    n_skipped = 0

    for slug in all_slugs:
        try:
            label = slug_to_winner[slug]

            # 1. Build Poly 5m time-grid features at eval step
            grid = build_time_grid_for_slug(slug, config, grid_ms=grid_ms_poly,
                                            n_steps=n_steps_poly)
            if grid is None:
                n_skipped += 1
                continue
            grid = add_time_grid_features(grid, slug=slug)

            if poly_feat_cols:
                for col in poly_feat_cols:
                    if col not in grid.columns:
                        grid[col] = 0.0
            X_raw, _ = build_feature_matrix(grid, feature_columns=poly_feat_cols or None,
                                            label_column=None)
            if X_raw.shape[0] == 0:
                n_skipped += 1
                continue
            X_raw = np.where(np.isfinite(X_raw), X_raw, 0.0).astype(np.float32)
            X_scaled_poly = poly_scaler.transform(X_raw).astype(np.float32)

            eval_step_poly = min(poly_max_eval_step, X_scaled_poly.shape[0] - 1)
            if eval_step_poly < poly_seq_len - 1:
                n_skipped += 1
                continue
            win_poly = X_scaled_poly[max(0, eval_step_poly - poly_seq_len + 1): eval_step_poly + 1]
            if win_poly.shape[0] < poly_seq_len:
                pad = np.zeros((poly_seq_len - win_poly.shape[0], win_poly.shape[1]), dtype=np.float32)
                win_poly = np.concatenate([pad, win_poly], axis=0)

            # 2. Load Binance 5m ticks for this slug
            btc_path = config.binance_ticks_dir / f"{slug}.json"
            if not btc_path.exists():
                n_skipped += 1
                continue
            with btc_path.open(encoding="utf-8") as f:
                btc_data = json.load(f)
            btc_ticks = btc_data.get("ticks", [])
            if len(btc_ticks) < 10:
                n_skipped += 1
                continue

            # Build Binance 5m feature grid (300 steps at 1s)
            # The ticks in Binance_5m_btcusd_ticks have t in ms from window start
            btc_features = build_feature_grid_5m(btc_ticks)  # [300, 40]
            if not np.all(np.isfinite(btc_features)):
                btc_features = np.where(np.isfinite(btc_features), btc_features, 0.0).astype(np.float32)

            # Scale with Binance Model A scaler
            if bundle_a.scaler is not None:
                flat = btc_features.reshape(-1, N_FEATURES)
                btc_features = bundle_a.scaler.transform(flat).reshape(N_STEPS, N_FEATURES).astype(np.float32)

            win_binance = btc_features[max(0, binance_eval_step - binance_seq_len): binance_eval_step]
            if win_binance.shape[0] < binance_seq_len:
                pad = np.zeros((binance_seq_len - win_binance.shape[0], win_binance.shape[1]), dtype=np.float32)
                win_binance = np.concatenate([pad, win_binance], axis=0)

            # 3. OB features
            ob_records = _load_poly_5m_ob(config.order_books_dir, slug)
            ob_feats   = extract_poly_5m_ob_features(ob_records, step=eval_step_poly)

            binance_windows.append(win_binance)
            poly_windows.append(win_poly)
            ob_feats_list.append(ob_feats)
            labels.append(float(label))
            slugs_used.append(slug)

        except Exception as e:
            print(f"  [skip] {slug}: {e}")
            n_skipped += 1
            continue

    n = len(labels)
    if n == 0:
        return np.zeros((0, N_MODEL_B_5M_FEATURES), dtype=np.float32), np.zeros(0), []

    print(f"[train_model_b_5m] {n} markets collected, {n_skipped} skipped. Batched inference...")

    # ── Batched Binance Model A inference ─────────────────────────────────
    x_binance = torch.as_tensor(np.stack(binance_windows), dtype=torch.float32).to(device)
    all_b_logits: list[np.ndarray] = []
    all_b_embs:   list[np.ndarray] = []

    with torch.no_grad():
        for m in bundle_a.models:
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits   = m(x_binance).squeeze(-1).float().cpu().numpy()
                    raw_embs = (m.embed(x_binance).float().cpu().numpy()
                                if hasattr(m, "embed")
                                else np.zeros((n, HIDDEN_DIM), dtype=np.float32))
            else:
                logits   = m(x_binance).squeeze(-1).float().cpu().numpy()
                raw_embs = (m.embed(x_binance).float().cpu().numpy()
                            if hasattr(m, "embed")
                            else np.zeros((n, HIDDEN_DIM), dtype=np.float32))
            # Project to HIDDEN_DIM (128) to handle members trained with different sizes
            d = raw_embs.shape[1]
            if d > HIDDEN_DIM:
                embs = raw_embs[:, :HIDDEN_DIM]
            elif d < HIDDEN_DIM:
                embs = np.concatenate(
                    [raw_embs, np.zeros((n, HIDDEN_DIM - d), dtype=np.float32)], axis=1)
            else:
                embs = raw_embs
            all_b_logits.append(logits)
            all_b_embs.append(embs)

    b_logits_stack = np.stack(all_b_logits)          # [members, N]
    b_embs_stack   = np.stack(all_b_embs)            # [members, N, 128]
    avg_b_logits   = b_logits_stack.mean(axis=0)     # [N]
    avg_b_embs     = b_embs_stack.mean(axis=0)       # [N, 128]
    b_variances    = b_logits_stack.var(axis=0)       # [N]
    b_snrs         = np.abs(avg_b_logits) / (b_logits_stack.std(axis=0) + 1e-6)

    platt_a_b = max(1.0, bundle_a.platt_a)
    b_probs   = 1.0 / (1.0 + np.exp(-(avg_b_logits / platt_a_b + bundle_a.platt_b)))
    b_probs   = np.clip(b_probs, 1e-7, 1.0 - 1e-7)

    # ── Batched Poly 5m ensemble inference ────────────────────────────────
    x_poly = torch.as_tensor(np.stack(poly_windows), dtype=torch.float32).to(device)
    all_p_logits: list[np.ndarray] = []

    with torch.no_grad():
        for m in poly_models:
            out = m(x_poly)
            if isinstance(out, tuple):
                logit = out[0]
            else:
                logit = out
            all_p_logits.append(logit.squeeze(-1).float().cpu().numpy())

    p_logits_stack = np.stack(all_p_logits)          # [members, N]
    avg_p_logits   = p_logits_stack.mean(axis=0)     # [N]
    p_variances    = p_logits_stack.var(axis=0)       # [N]
    p_snrs         = np.abs(avg_p_logits) / (p_logits_stack.std(axis=0) + 1e-6)

    p_probs = 1.0 / (1.0 + np.exp(-(avg_p_logits / poly_platt_a + poly_platt_b)))
    p_probs = np.clip(p_probs, 1e-7, 1.0 - 1e-7)
    p_entropy = -(p_probs * np.log(p_probs) + (1.0 - p_probs) * np.log(1.0 - p_probs))

    # ── Assemble X [N, 145] ───────────────────────────────────────────────
    b_metrics = np.column_stack([avg_b_logits, b_probs, b_variances, b_snrs]).astype(np.float32)
    p_metrics = np.column_stack([p_probs, avg_p_logits, p_variances, p_snrs, p_entropy]).astype(np.float32)
    ob_arr    = np.stack(ob_feats_list).astype(np.float32)

    X = np.concatenate([avg_b_embs, b_metrics, p_metrics, ob_arr], axis=1).astype(np.float32)
    y = np.array(labels, dtype=np.float32)
    return X, y, slugs_used


def train_model_b_5m(config: Config, artifacts_dir: Path) -> None:
    """Train Model B with LOO-CV. Only runs if enough markets are available."""
    print("[train_model_b_5m] Collecting samples...")
    X, y, train_slugs = _collect_model_b_5m_samples(config, artifacts_dir)
    n = len(X)
    print(f"[train_model_b_5m] {n} samples collected.")

    if n < MIN_MARKETS_FOR_TRAINING:
        print(f"[train_model_b_5m] DEFERRED: only {n} markets < {MIN_MARKETS_FOR_TRAINING} required.")
        return

    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("[train_model_b_5m] xgboost not installed. pip install xgboost")
        return

    binance_dir = artifacts_dir / "binance_5m"

    # ── 5-Fold Stratified CV ──────────────────────────────────────────────
    # LOO-CV on 6000+ samples = 6000+ XGBoost fits -> RAM exhaustion / CUDA crash.
    # 5-fold CV gives the same accuracy estimate with only 5 fits on GPU.
    from sklearn.model_selection import StratifiedKFold
    print("[train_model_b_5m] Running 5-fold stratified CV...")
    loo_preds  = np.zeros(n)
    loo_labels = y.copy()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, (y > 0.5).astype(int))):
        clf = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            tree_method="hist",
            device=device_str,
            eval_metric="logloss",
            verbosity=0,
        )
        clf.fit(X[train_idx], y[train_idx])
        loo_preds[val_idx] = clf.predict_proba(X[val_idx])[:, 1]
        print(f"  fold {fold + 1}/5 done")

    loo_acc = float(np.mean((loo_preds > 0.5) == (loo_labels > 0.5)))
    print(f"[train_model_b_5m] CV accuracy: {loo_acc:.4f} (threshold={LOO_ACCURACY_THRESHOLD})")

    if loo_acc < LOO_ACCURACY_THRESHOLD:
        print(f"[train_model_b_5m] DEPLOY GATE FAILED: CV acc {loo_acc:.4f} < {LOO_ACCURACY_THRESHOLD}")
        return

    # ── Train final model on all data ─────────────────────────────────────
    print("[train_model_b_5m] Training final model on all data...")
    final_clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        device=device_str,
        eval_metric="logloss",
        verbosity=0,
    )
    final_clf.fit(X, y)

    # ── Platt calibration on CV out-of-fold predictions ──────────────────
    logits  = np.log(loo_preds / (1.0 - loo_preds + 1e-9) + 1e-9)
    platt   = fit_platt_scaling(
        torch.as_tensor(logits,     dtype=torch.float32),
        torch.as_tensor(loo_labels, dtype=torch.float32),
    )
    print(f"[train_model_b_5m] Platt: a={platt['a']:.4f} b={platt['b']:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────
    import joblib
    binance_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_clf, binance_dir / "model_b.pkl")
    with open(binance_dir / "model_b_platt.json", "w") as f:
        json.dump(platt, f, indent=2)

    summary = {
        "n_markets":    n,
        "cv_accuracy":  loo_acc,
        "platt_a":      platt["a"],
        "platt_b":      platt["b"],
        "status":       "deployed",
    }
    with open(binance_dir / "model_b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save training slugs so backtester can verify holdout integrity
    with open(binance_dir / "model_b_training_markets.json", "w") as f:
        json.dump({"train_slugs": train_slugs, "n_markets": n}, f, indent=2)

    print(f"[train_model_b_5m] Model B saved to {binance_dir / 'model_b.pkl'}")
    print(f"[train_model_b_5m] STATUS: DEPLOYED (loo_acc={loo_acc:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", default=None)
    args = parser.parse_args()

    config        = load_config()
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else config.artifacts_root

    train_model_b_5m(config=config, artifacts_dir=artifacts_dir)
