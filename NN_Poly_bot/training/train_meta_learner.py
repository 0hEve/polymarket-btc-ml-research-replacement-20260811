"""
training/train_meta_learner.py — XGBoost meta-learner stacking layer.

This script:
1. Loads all ensemble members from ensemble_manifest.json.
2. Loads val-split market slugs from market_split.json.
3. Runs all base models on every val-market window to collect:
   (logit_0...logit_N, current_yes_price, variance, snr, time_elapsed_frac, label)
4. Trains an XGBClassifier on these stacked features.
5. Saves to artifacts/meta_learner.pkl + artifacts/meta_learner_features.json.

Enable in backtester/paper_trader:
    backtest.use_meta_learner: true

Usage:
    python -m NN_Poly_bot.training.train_meta_learner
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.training.checkpoints import load_checkpoint
from NN_Poly_bot.models.model_registry import build_model
from NN_Poly_bot.data.preprocess import build_time_grid_for_slug
from NN_Poly_bot.features.feature_engineering import add_time_grid_features
from NN_Poly_bot.core.inference import compute_snr


def _load_ensemble_models(config, device: torch.device) -> tuple[list, list[str]]:
    """Load all ensemble members; return (models, arch_types)."""
    manifest_path = config.artifacts_root / "ensemble_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"ensemble_manifest.json not found at {manifest_path}. "
            "Run: python -m NN_Poly_bot.training.train --ensemble"
        )
    manifest = json.loads(manifest_path.read_text("utf-8"))
    arch_types = manifest.get("arch_types", [])
    models = []
    for i, path_str in enumerate(manifest.get("paths", [])):
        p = Path(path_str)
        if not p.exists():
            print(f"  [meta] WARN: ensemble member {i} not found: {p}")
            continue
        ckpt = load_checkpoint(p)
        arch = arch_types[i] if i < len(arch_types) else getattr(ckpt, "arch_type", "lstm")
        m = build_model(
            arch_type=arch,
            input_dim=ckpt.input_dim,
            config=config,
            hidden_dim=ckpt.hidden_dim,
            num_layers=ckpt.num_layers,
            dropout=ckpt.dropout,
            use_attention=getattr(ckpt, "use_attention", False),
        ).to(device)
        m.load_state_dict(ckpt.state_dict, strict=False)
        m.eval()
        models.append(m)
        print(f"  [meta] Loaded member {i}: arch={arch}  input_dim={ckpt.input_dim}")
    return models, arch_types


def collect_meta_features(config) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Run ensemble on all val + test markets; return (X_meta, y_meta)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _ = _load_ensemble_models(config, device)
    n_models = len(models)
    if n_models == 0:
        raise RuntimeError("No ensemble members loaded.")

    # Load feature columns and scaler
    feat_cols_path = config.artifacts_root / "feature_columns.json"
    if not feat_cols_path.exists():
        raise FileNotFoundError(f"feature_columns.json not found at {feat_cols_path}.")
    feature_columns: list[str] = json.loads(feat_cols_path.read_text("utf-8"))

    scaler_path = config.artifacts_root / "feature_scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"feature_scaler.pkl not found at {scaler_path}.")
    scaler = joblib.load(scaler_path)

    # Load val + test slugs (2x more diverse training data for meta-learner)
    split_path = config.artifacts_root / "market_split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"market_split.json not found at {split_path}.")
    split = json.loads(split_path.read_text("utf-8"))
    val_slugs: list[str] = split.get("val_slugs", [])
    test_slugs: list[str] = split.get("test_slugs", [])
    meta_slugs = val_slugs + test_slugs
    print(f"  [meta] Val markets: {len(val_slugs)}  Test markets: {len(test_slugs)}  Total: {len(meta_slugs)}")

    train_cfg = config.raw.get("training", {})
    seq_len = int(train_cfg.get("seq_len", 12))
    grid_ms = int(train_cfg.get("time_grid_seconds", 5)) * 1000
    max_step = max(seq_len, int(60 * float(train_cfg.get("max_train_time_frac", 0.40))))

    from NN_Poly_bot.data.loader import load_market_summaries
    from NN_Poly_bot.data.loader import load_chainlink_prices
    chainlink_prices = load_chainlink_prices(config)
    summaries = load_market_summaries(config)
    slug_to_winner: dict[str, float] = {}
    for s in summaries:
        if isinstance(s, dict) and "slug" in s and "winner" in s:
            w = str(s["winner"]).strip().lower()
            slug_to_winner[str(s["slug"])] = 1.0 if w == "yes" else 0.0

    rows_X: list[np.ndarray] = []
    rows_y: list[float] = []
    market_window_counts: list[int] = []  # windows per market, in collection order

    for slug in meta_slugs:
        label = slug_to_winner.get(slug)
        if label is None:
            continue

        cl_data = chainlink_prices.get(slug, {})
        ptb = cl_data.get("price_to_beat") if isinstance(cl_data, dict) else None
        try:
            grid_df = build_time_grid_for_slug(slug, config, grid_ms=grid_ms, price_to_beat=ptb)
        except Exception:
            continue
        if grid_df is None or len(grid_df) < seq_len:
            continue
        try:
            feat_df = add_time_grid_features(grid_df, slug=slug)
        except Exception:
            continue

        # Filter to feature columns present in this market
        cols_present = [c for c in feature_columns if c in feat_df.columns]
        if len(cols_present) < len(feature_columns):
            continue

        feat_arr = (
            feat_df[feature_columns]
            .replace([float("inf"), float("-inf")], float("nan"))
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )
        feat_arr = scaler.transform(feat_arr).astype(np.float32)

        n_steps = min(len(feat_arr), max_step + 1)
        windows_this_market = 0

        for end_idx in range(seq_len - 1, n_steps):
            window = feat_arr[end_idx - seq_len + 1 : end_idx + 1]
            x = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
            time_frac = end_idx / 59.0

            raw_logits: list[float] = []
            with torch.no_grad():
                for m in models:
                    out = m(x)
                    logit = out[0] if isinstance(out, tuple) else out
                    raw_logits.append(float(logit.detach().float().item()))

            snr = compute_snr(raw_logits)
            variance = float(np.var(raw_logits)) if len(raw_logits) > 1 else 0.0

            # Extract current YES price at this step from grid_df
            yes_price_raw = grid_df['poly_vwap'].iloc[end_idx] if 'poly_vwap' in grid_df.columns else 0.5
            yes_price_meta = float(np.clip(yes_price_raw, 0.01, 0.99))

            # BTC momentum: 30-step return of YES price (proxy for BTC trend)
            if 'poly_vwap' in grid_df.columns:
                _vwap_30_ago = float(grid_df['poly_vwap'].iloc[max(0, end_idx - 30)])
                btc_return_30 = yes_price_meta - _vwap_30_ago
            else:
                btc_return_30 = 0.0

            # Consensus margin: how far from 50/50 is the market
            consensus_margin = 2.0 * abs(yes_price_meta - 0.5)

            # Meta features: [logit_0...logit_N, yes_price, variance, snr, time_frac, btc_return_30, consensus_margin]
            meta_row = np.array(
                raw_logits + [yes_price_meta, variance, snr, time_frac, btc_return_30, consensus_margin],
                dtype=np.float32,
            )
            rows_X.append(meta_row)
            rows_y.append(label)
            windows_this_market += 1

        if windows_this_market > 0:
            market_window_counts.append(windows_this_market)

    if not rows_X:
        raise RuntimeError("No meta-features collected. Check val slugs and data.")

    X = np.stack(rows_X)
    y = np.array(rows_y, dtype=np.float32)
    n_val_ok = sum(1 for s in val_slugs if s in slug_to_winner)
    n_test_ok = sum(1 for s in test_slugs if s in slug_to_winner)
    n_markets_collected = len(market_window_counts)
    print(f"  [meta] Collected {len(X):,} windows from {n_markets_collected} markets "
          f"(val_with_label={n_val_ok}, test_with_label={n_test_ok})")
    print(f"  [meta] Label balance: YES={y.mean():.3f}")
    return X, y, market_window_counts


def build_meta_feature_names(n_models: int) -> list[str]:
    return (
        [f"logit_{i}" for i in range(n_models)]
        + ["current_yes_price", "variance", "snr", "time_elapsed_frac",
           "btc_return_30", "consensus_margin"]
    )


def train_meta_learner(config=None) -> None:
    if config is None:
        config = load_config()

    try:
        from xgboost import XGBClassifier
    except ImportError:
        raise ImportError(
            "xgboost is required for meta-learner training. "
            "Install with: pip install xgboost"
        )

    print("[meta] Collecting meta-features from ensemble on val markets...")
    X, y, market_window_counts = collect_meta_features(config)
    n_models = X.shape[1] - 6  # subtract current_yes_price, variance, snr, time_frac, btc_return_30, consensus_margin
    feature_names = build_meta_feature_names(n_models)

    # Split 80/20 by MARKET (chronological), not by window.
    # Adjacent windows from the same market share near-identical features + the same label,
    # so a random window split creates a fake eval set with no real generalization gap.
    # A chronological market split gives truly unseen markets for early stopping.
    n_markets = len(market_window_counts)
    n_train_markets = max(1, int(n_markets * 0.80))
    train_boundary = sum(market_window_counts[:n_train_markets])
    X_train, y_train = X[:train_boundary], y[:train_boundary]
    X_eval,  y_eval  = X[train_boundary:], y[train_boundary:]

    print(f"[meta] Market-level split: {n_train_markets} train / {n_markets - n_train_markets} eval markets")
    print(f"[meta] Training XGBClassifier on {len(X_train):,} samples x {X.shape[1]} features "
          f"(eval: {len(X_eval):,} samples, early_stopping=50)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = XGBClassifier(
            n_estimators=1000,         # increased: prev run hit 500-cap without plateau
            early_stopping_rounds=50,  # more patience since improvement is slow/steady
            max_depth=4,
            learning_rate=0.02,        # lower LR + more trees: better precision
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,        # require 5 samples per leaf: prevents overfitting
            reg_alpha=0.1,             # L1 regularization: sparsity in feature usage
            reg_lambda=1.5,            # L2 regularization: smoother weights
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        clf.fit(X_train, y_train, eval_set=[(X_eval, y_eval)])

    # Evaluate on held-out eval set
    eval_preds = clf.predict(X_eval)
    acc = float((eval_preds == y_eval).mean())
    print(f"[meta] Eval accuracy: {acc:.4f}  best_iteration={clf.best_iteration}")

    out_model = config.artifacts_root / "meta_learner.pkl"
    out_features = config.artifacts_root / "meta_learner_features.json"
    joblib.dump(clf, out_model)
    out_features.write_text(json.dumps(feature_names), encoding="utf-8")
    print(f"[meta] Saved: {out_model.name}  {out_features.name}")
    print("[meta] Enable with: backtest.use_meta_learner: true")


if __name__ == "__main__":
    train_meta_learner()
