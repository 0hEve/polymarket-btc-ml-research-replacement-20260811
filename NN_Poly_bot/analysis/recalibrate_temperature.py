"""
Rolling temperature recalibration.

Loads ensemble models, runs inference on recent N markets (from market_summaries.json),
fits a new temperature parameter via LBFGS on (logit, label) pairs, and
saves updated temperature.json.

Usage:
    python -m NN_Poly_bot.analysis.recalibrate_temperature [--recent N] [--dry-run]

Args:
    --recent N    Number of most recent resolved markets to use (default: 300)
    --dry-run     Print new temperature but do NOT save
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.data.preprocess import build_time_grid_for_slug
from NN_Poly_bot.data.loader import load_market_summaries
from NN_Poly_bot.features.feature_engineering import add_time_grid_features
from NN_Poly_bot.models.model_registry import build_model
from NN_Poly_bot.training.checkpoints import load_checkpoint


def _load_ensemble(config, device):
    """Load all ensemble members from manifest (or single model as fallback)."""
    models = []
    manifest_path = config.artifacts_root / "ensemble_manifest.json"
    backtest_cfg = config.raw.get("backtest", {})
    if bool(backtest_cfg.get("use_ensemble", False)) and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        arch_types = manifest.get("arch_types", [])
        for idx, path_str in enumerate(manifest.get("paths", [])):
            p = Path(path_str)
            if not p.exists():
                continue
            ckpt = load_checkpoint(p)
            arch = arch_types[idx] if idx < len(arch_types) else getattr(ckpt, "arch_type", "lstm")
            m = build_model(
                arch_type=arch, input_dim=ckpt.input_dim, config=config,
                hidden_dim=ckpt.hidden_dim, num_layers=ckpt.num_layers,
                dropout=ckpt.dropout,
                use_attention=getattr(ckpt, "use_attention", False),
                use_dual_output=False,
            ).to(device)
            m.load_state_dict(ckpt.state_dict, strict=False)
            m.eval()
            models.append(m)
    if not models:
        model_path = config.artifacts_root / "sequence_model_reg.pt"
        ckpt = load_checkpoint(model_path)
        m = build_model(
            arch_type=getattr(ckpt, "arch_type", "lstm"),
            input_dim=ckpt.input_dim, config=config,
            hidden_dim=ckpt.hidden_dim, num_layers=ckpt.num_layers,
            dropout=ckpt.dropout,
            use_attention=getattr(ckpt, "use_attention", False),
        ).to(device)
        m.load_state_dict(ckpt.state_dict, strict=False)
        m.eval()
        models.append(m)
    return models


def recalibrate_temperature(n_recent: int = 300, dry_run: bool = False) -> None:
    cfg = load_config()
    import joblib
    device = torch.device("cpu")
    train_cfg = cfg.raw.get("training", {})
    seq_len = int(train_cfg.get("seq_len", 24))
    grid_ms = int(train_cfg.get("time_grid_seconds", 5)) * 1000

    print(f"[recalibrate] Loading ensemble from {cfg.artifacts_root}")
    models = _load_ensemble(cfg, device)
    print(f"[recalibrate] {len(models)} model(s) loaded")

    scaler_path = cfg.artifacts_root / "feature_scaler.pkl"
    scaler = joblib.load(scaler_path)

    feature_cols_path = cfg.artifacts_root / "feature_columns.json"
    feature_columns = json.loads(feature_cols_path.read_text("utf-8"))

    # Load market summaries for labels
    summaries = load_market_summaries(cfg)
    slug_to_winner: dict[str, float] = {}
    for s in summaries:
        w = str(s.get("winner", "")).lower()
        if w in ("yes", "no"):
            slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0

    # Select most recent N resolved markets
    resolved_slugs = list(slug_to_winner.keys())[-n_recent:]
    print(f"[recalibrate] Using {len(resolved_slugs)} recent resolved markets for calibration")

    logits_list: list[float] = []
    labels_list: list[float] = []
    skipped = 0

    for slug in resolved_slugs:
        label = slug_to_winner[slug]
        try:
            grid = build_time_grid_for_slug(slug, cfg, grid_ms=grid_ms)
        except Exception:
            skipped += 1
            continue
        if grid is None or len(grid) < seq_len:
            skipped += 1
            continue
        try:
            grid = add_time_grid_features(grid, slug=slug)
        except Exception:
            skipped += 1
            continue

        cols_present = [c for c in feature_columns if c in grid.columns]
        if len(cols_present) < len(feature_columns) * 0.9:
            skipped += 1
            continue

        feat = grid[feature_columns].fillna(0.0).to_numpy(dtype=np.float32)
        feat = scaler.transform(feat)
        # Use last seq_len rows
        window = feat[-seq_len:]
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            raw_logits = []
            for m in models:
                out = m(x)
                logit = out[0] if isinstance(out, tuple) else out
                raw_logits.append(float(logit.float().item()))
            avg_logit = float(np.mean(raw_logits))

        logits_list.append(avg_logit)
        labels_list.append(label)

    n_valid = len(logits_list)
    print(f"[recalibrate] Valid markets: {n_valid}  Skipped: {skipped}")
    if n_valid < 20:
        print("[recalibrate] Not enough data for reliable calibration (need >=20). Aborting.")
        return

    logits_t = torch.tensor(logits_list, dtype=torch.float32)
    labels_t = torch.tensor(labels_list, dtype=torch.float32)

    # Read current temperature as starting point
    temp_path = cfg.artifacts_root / "temperature.json"
    current_temp = 1.0
    if temp_path.exists():
        try:
            current_temp = float(json.loads(temp_path.read_text("utf-8")).get("temperature", 1.0))
        except Exception:
            pass

    # Fit temperature via LBFGS
    log_temp = nn.Parameter(torch.log(torch.tensor([current_temp])))
    optimizer = optim.LBFGS([log_temp], lr=0.01, max_iter=200)
    criterion = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        T = torch.exp(log_temp)
        scaled_logits = logits_t / T
        loss = criterion(scaled_logits, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    new_temp = float(torch.exp(log_temp).item())
    new_temp = max(0.1, min(10.0, new_temp))  # clamp to sane range

    # Compute NLL before and after
    old_nll = float(criterion(logits_t / current_temp, labels_t).item())
    new_nll = float(criterion(logits_t / new_temp, labels_t).item())

    print(f"\n  Old temperature : {current_temp:.4f}  NLL={old_nll:.4f}")
    print(f"  New temperature : {new_temp:.4f}  NLL={new_nll:.4f}")
    print(f"  Improvement     : {(old_nll - new_nll)*100:.2f}% NLL reduction")

    if dry_run:
        print("\n  [dry-run] Not saving. Remove --dry-run to apply.")
        return

    temp_path.write_text(json.dumps({"temperature": new_temp}), encoding="utf-8")
    print(f"\n  Saved temperature.json -> T={new_temp:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recalibrate ensemble temperature")
    parser.add_argument("--recent", type=int, default=300,
                        help="Number of most recent resolved markets to use")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print new temperature without saving")
    args = parser.parse_args()
    recalibrate_temperature(n_recent=args.recent, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
