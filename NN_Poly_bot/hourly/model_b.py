"""
hourly/model_b.py — Polymarket Adaptor (Model B) skeleton.

Model B is an XGBoost classifier that combines:
    - Model A embedding (128-dim hidden state, averaged across members)
    - Model A prediction metrics (logit, prob, variance, SNR) — 4 features
    - Polymarket OB features (spread, rel_spread, ob_imbalance, depth_ratio,
      bid/ask depths) — 8 features

Status: ACTIVE — requires 300+ Polymarket 1h markets (currently ~372).
Deploy gate: LOO accuracy > 54%. If gate fails, Model A remains sole signal.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ── Feature specification ─────────────────────────────────────────────────────

HIDDEN_DIM = 128  # Model A embedding dimension

# Model A features appended to the embedding
MODEL_A_FEATURE_NAMES = [
    "model_a_logit",
    "model_a_prob",
    "model_a_variance",
    "model_a_snr",
]

# Polymarket OB features
POLY_OB_FEATURE_NAMES = [
    "ob_spread",
    "ob_rel_spread",
    "ob_imbalance",
    "ob_depth_ratio",
    "ob_bid_depth_log",
    "ob_ask_depth_log",
    "ob_mid_price",
    "ob_tick_pressure",
]

# Total feature count = 128 (embedding) + 4 (model_a) + 8 (poly_ob)
MODEL_B_FEATURES = (
    [f"emb_{i}" for i in range(HIDDEN_DIM)]
    + MODEL_A_FEATURE_NAMES
    + POLY_OB_FEATURE_NAMES
)
N_MODEL_B_FEATURES = len(MODEL_B_FEATURES)

# Minimum markets before training
MIN_MARKETS_FOR_TRAINING = 300
LOO_ACCURACY_THRESHOLD   = 0.54


@dataclass
class ModelBBundle:
    """Loaded Model B ready for inference. None if not yet trained."""
    model:          Optional[object]  # XGBClassifier or None
    platt_a:        float = 1.0
    platt_b:        float = 0.0
    feature_names:  list[str] = field(default_factory=lambda: MODEL_B_FEATURES)
    is_trained:     bool = False


def extract_poly_ob_features(ob_records: list[dict], step: int, grid_ms: int = 30_000) -> np.ndarray:
    """Extract Polymarket OB features at a given step.

    Args:
        ob_records: List of OB snapshots from load_poly_1h_ob()
        step:       Current step (0-indexed)
        grid_ms:    Bin width in milliseconds

    Returns:
        np.ndarray of shape [8] (POLY_OB_FEATURE_NAMES)
    """
    step_ms = step * grid_ms
    # Find the most recent OB snapshot at or before this step
    relevant = [r for r in ob_records if r.get("t", 0) <= step_ms]
    if not relevant:
        relevant = ob_records[:1] if ob_records else []

    if not relevant:
        return np.zeros(8, dtype=np.float32)

    rec = max(relevant, key=lambda r: r.get("t", 0))
    yes_bids = rec.get("yes_bids") or []
    yes_asks = rec.get("yes_asks") or []

    bb = float(yes_bids[0][0]) if yes_bids else 0.0
    ba = float(yes_asks[0][0]) if yes_asks else 0.0
    mid = (bb + ba) / 2.0 if (bb > 0 and ba > 0) else 0.5

    spread     = ba - bb if (ba > bb) else 0.0
    rel_spread = spread / max(mid, 0.01)

    bid_depth  = sum(float(b[1]) for b in yes_bids[:5]) if yes_bids else 0.0
    ask_depth  = sum(float(a[1]) for a in yes_asks[:5]) if yes_asks else 0.0
    total_d    = bid_depth + ask_depth

    ob_imbalance = (bid_depth - ask_depth) / max(total_d, 1e-6)
    depth_ratio  = bid_depth / max(ask_depth, 1e-6)

    log_bid = float(np.log1p(bid_depth))
    log_ask = float(np.log1p(ask_depth))

    # Tick pressure: how far mid is from 0.5 (directional signal)
    tick_pressure = (mid - 0.5) * 2.0

    return np.array([
        spread, rel_spread, ob_imbalance, depth_ratio,
        log_bid, log_ask, mid, tick_pressure,
    ], dtype=np.float32)


def build_model_b_input(
    embedding: np.ndarray,        # [128]
    model_a_pred: dict,           # from infer_model_a()
    ob_features: np.ndarray,      # [8]
) -> np.ndarray:
    """Concatenate embedding + Model A metrics + OB features into input vector.

    Returns np.ndarray of shape [140].
    """
    a_feats = np.array([
        model_a_pred.get("avg_logit", 0.0),
        model_a_pred.get("pred_yes",  0.5),
        model_a_pred.get("variance",  0.0),
        model_a_pred.get("snr",       0.0),
    ], dtype=np.float32)

    return np.concatenate([embedding, a_feats, ob_features])


def load_model_b(artifacts_dir: Path) -> ModelBBundle:
    """Load Model B if it exists, else return an untrained bundle."""
    model_path = artifacts_dir / "model_b.pkl"
    platt_path = artifacts_dir / "model_b_platt.json"

    if not model_path.exists():
        return ModelBBundle(model=None, is_trained=False)

    try:
        import joblib
        model = joblib.load(model_path)
        platt_a, platt_b = 1.0, 0.0
        if platt_path.exists():
            with platt_path.open() as f:
                pd = json.load(f)
            platt_a = max(1.0, float(pd.get("a", 1.0)))
            platt_b = float(pd.get("b", 0.0))
        print(f"[model_b] Loaded Model B from {model_path}")
        return ModelBBundle(model=model, platt_a=platt_a, platt_b=platt_b, is_trained=True)
    except Exception as e:
        print(f"[model_b] Could not load Model B: {e}")
        return ModelBBundle(model=None, is_trained=False)


def infer_model_b(bundle: ModelBBundle, x: np.ndarray) -> Optional[float]:
    """Run Model B inference.

    Args:
        bundle: Loaded ModelBBundle (is_trained must be True)
        x:      Feature vector of shape [N_MODEL_B_FEATURES]

    Returns:
        Calibrated probability [0, 1], or None if not trained.
    """
    if not bundle.is_trained or bundle.model is None:
        return None

    import torch
    try:
        prob_raw = float(bundle.model.predict_proba(x.reshape(1, -1))[0, 1])
        # Apply Platt transform to calibrate
        import math
        logit = math.log(prob_raw / (1.0 - prob_raw + 1e-9) + 1e-9)
        calibrated = 1.0 / (1.0 + math.exp(-(logit / bundle.platt_a + bundle.platt_b)))
        return float(calibrated)
    except Exception:
        return None
