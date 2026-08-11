"""Permutation importance on the validation set after training.

Identifies whether the model actually uses microstructure features
(ob_imbalance, trigger_yes_frac, vol) vs just parroting price_level.

Usage:
    python -m NN_Poly_bot.analysis.feature_importance
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import torch

from NN_Poly_bot.config.env import Config, load_config
from NN_Poly_bot.models.model_registry import build_model
from NN_Poly_bot.training.checkpoints import load_checkpoint
from NN_Poly_bot.training.data_pipeline import build_time_grid_records


def _accuracy(model: torch.nn.Module, X: np.ndarray, y: np.ndarray,
              device: torch.device, batch_size: int = 2048) -> float:
    """Compute binary accuracy for pre-built 3D windows."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i+batch_size], dtype=torch.float32).to(device)
            yb = y[i:i+batch_size]
            preds = model(xb).sigmoid().cpu().numpy().flatten()
            pred_cls = (preds > 0.5).astype(np.float32)
            correct += (pred_cls == yb).sum()
            total += len(yb)
    return float(correct) / max(total, 1)


def _materialize_windows(
    records: list,
    seq_len: int,
    feature_columns: list[str],
    record_feat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Materialize sliding windows from time-grid records into (X, y) arrays.

    Aligns record feature columns to the saved feature_columns ordering so the
    array matches what the model expects.
    """
    # Build index mapping: record_feat_cols -> feature_columns positions
    rec_idx = {c: i for i, c in enumerate(record_feat_cols)}
    col_indices = [rec_idx[c] for c in feature_columns if c in rec_idx]
    aligned_cols = [c for c in feature_columns if c in rec_idx]
    n_feat = len(aligned_cols)

    total = sum(max(0, len(r[3]) - seq_len + 1) for r in records)
    X = np.empty((total, seq_len, n_feat), dtype=np.float32)
    y = np.empty(total, dtype=np.float32)
    pos = 0
    for _slug, label, _midx, feat, _conf in records:
        n_win = max(0, len(feat) - seq_len + 1)
        for w in range(n_win):
            X[pos] = feat[w : w + seq_len][:, col_indices]
            y[pos] = label
            pos += 1
    return X, y, aligned_cols


def permutation_importance(
    config: Config,
    n_repeats: int = 5,
) -> dict[str, float]:
    """Run permutation importance on the validation set.

    Returns a dict mapping feature_name -> mean accuracy drop when that
    feature is shuffled.
    """
    SEQ_LEN = int(config.raw.get("training", {}).get("seq_len", 12))

    # Load artifacts
    cols_path = config.artifacts_root / "feature_columns.json"
    feature_columns: list[str] = json.loads(cols_path.read_text(encoding="utf-8"))

    scaler = joblib.load(config.artifacts_root / "feature_scaler.pkl")
    checkpoint = load_checkpoint(config.artifacts_root / "sequence_model_reg.pt")
    arch_type = getattr(checkpoint, "arch_type", "lstm")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        arch_type=arch_type,
        input_dim=checkpoint.input_dim,
        config=config,
        hidden_dim=checkpoint.hidden_dim,
        num_layers=checkpoint.num_layers,
        dropout=checkpoint.dropout,
        use_attention=getattr(checkpoint, "use_attention", True),
    ).to(device)
    model.load_state_dict(checkpoint.state_dict)
    model.eval()
    print(f"Loaded model: arch={arch_type} input_dim={checkpoint.input_dim}")

    # Load val slugs from the saved market split (same split used during training)
    split_path = config.artifacts_root / "market_split.json"
    val_slugs: set[str] = set()
    if split_path.exists():
        split_data = json.loads(split_path.read_text(encoding="utf-8"))
        val_slugs = set(split_data.get("val_slugs", []))
        print(f"Val slugs from market_split.json: {len(val_slugs)}")
    else:
        print("[WARN] market_split.json not found — using all markets")

    # Build time-grid records (same pipeline as training)
    print("Building time-grid records (val subset)...")
    records, record_feat_cols = build_time_grid_records(config, seq_len=SEQ_LEN)

    # Filter to val slugs
    if val_slugs:
        val_records = [r for r in records if r[0] in val_slugs]
    else:
        val_records = records
    print(f"Val records: {len(val_records)} markets")

    if not val_records:
        print("[ERROR] No val records found. Check market_split.json and data.")
        return {}

    # Materialize windows, aligned to saved feature_columns ordering
    X, y, aligned_cols = _materialize_windows(
        val_records, SEQ_LEN, feature_columns, record_feat_cols
    )
    n_feat = X.shape[2]
    print(f"Validation windows: {len(X)} | features: {n_feat}")

    if aligned_cols != feature_columns:
        missing = [c for c in feature_columns if c not in aligned_cols]
        if missing:
            print(f"[WARN] {len(missing)} feature(s) missing from records: {missing}")

    # Scale using saved scaler (fitted on train split only)
    X_flat = scaler.transform(X.reshape(-1, n_feat))
    X = X_flat.reshape(X.shape).astype(np.float32)

    # Baseline accuracy
    baseline_acc = _accuracy(model, X, y, device)
    print(f"Baseline validation accuracy: {baseline_acc:.4f}")

    # Permute each feature and measure accuracy drop
    importance: dict[str, float] = {}
    for feat_idx, feat_name in enumerate(aligned_cols):
        drops = []
        for _ in range(n_repeats):
            X_permuted = X.copy()
            perm = np.random.permutation(len(X_permuted))
            X_permuted[:, :, feat_idx] = X_permuted[perm, :, feat_idx]
            acc = _accuracy(model, X_permuted, y, device)
            drops.append(baseline_acc - acc)
        mean_drop = float(np.mean(drops))
        importance[feat_name] = mean_drop
        print(f"  {feat_name:30s}: drop = {mean_drop:+.4f}")

    # Sort by importance
    importance = dict(sorted(importance.items(), key=lambda x: -x[1]))

    # Save results
    out_path = config.artifacts_root / "feature_importance.json"
    out_path.write_text(json.dumps(importance, indent=2), encoding="utf-8")
    print(f"\nSaved feature importance to {out_path}")

    # Summary
    print("\n=== Top 10 Most Important Features ===")
    for i, (name, drop) in enumerate(importance.items()):
        if i >= 10:
            break
        print(f"  {i+1:2d}. {name:30s} {drop:+.4f}")

    if "price_level" in importance:
        pl_rank = list(importance.keys()).index("price_level") + 1
        pl_drop = importance["price_level"]
        total_drop = sum(importance.values())
        pl_share = pl_drop / total_drop if total_drop > 0 else 0
        print(f"\nprice_level rank: #{pl_rank}, accounts for {pl_share:.1%} of total importance")
        if pl_share > 0.5:
            print("WARNING: price_level dominates. Model may have no microstructure edge.")

    return importance


if __name__ == "__main__":
    cfg = load_config()
    permutation_importance(cfg)
