"""
binance_5m/model_b_5m.py — Polymarket 5m Adaptor (Model B).

Model B is an XGBoost classifier that combines:
    - Binance Model A 5m embedding (128-dim) — price microstructure signal
    - Binance Model A 5m metrics (logit, prob, variance, snr) — 4 features
    - 5m Poly ensemble metrics (pred_yes, avg_logit, variance, snr, entropy) — 5 features
    - Polymarket 5m OB features (spread, rel_spread, imbalance, ...) — 8 features

Total: 145 features.

Deploy gate: LOO accuracy > 54%. If gate fails, 5m Poly ensemble remains sole signal.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ── Feature specification ─────────────────────────────────────────────────────

HIDDEN_DIM = 128

BINANCE_MODEL_A_FEATURE_NAMES = [
    "binance_a_logit",
    "binance_a_prob",
    "binance_a_variance",
    "binance_a_snr",
]

POLY_5M_ENSEMBLE_FEATURE_NAMES = [
    "poly_pred_yes",
    "poly_avg_logit",
    "poly_variance",
    "poly_snr",
    "poly_entropy",
]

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

MODEL_B_5M_FEATURES = (
    [f"emb_{i}" for i in range(HIDDEN_DIM)]
    + BINANCE_MODEL_A_FEATURE_NAMES
    + POLY_5M_ENSEMBLE_FEATURE_NAMES
    + POLY_OB_FEATURE_NAMES
)
N_MODEL_B_5M_FEATURES = len(MODEL_B_5M_FEATURES)  # 145

LOO_ACCURACY_THRESHOLD   = 0.54
MIN_MARKETS_FOR_TRAINING = 300


@dataclass
class ModelB5mBundle:
    """Loaded Model B ready for inference. None if not yet trained."""
    model:          Optional[object]   # XGBClassifier or None
    platt_a:        float = 1.0
    platt_b:        float = 0.0
    feature_names:  list[str] = field(default_factory=lambda: MODEL_B_5M_FEATURES)
    is_trained:     bool = False


def extract_poly_5m_ob_features(
    ob_records: list[dict],
    step: int,
    grid_ms: int = 5_000,  # 5s bins for the Poly 5m grid
) -> np.ndarray:
    """Extract Poly 5m order-book features at a given step.

    Args:
        ob_records: List of OB snapshots (from logs/btc_5m_logs/order_books/)
        step:       Current step index (0-indexed)
        grid_ms:    Bin width in milliseconds (default 5000ms for 5m grid)

    Returns:
        np.ndarray of shape [8] (POLY_OB_FEATURE_NAMES).
    """
    step_ms = step * grid_ms
    relevant = [r for r in ob_records if r.get("t", 0) <= step_ms]
    if not relevant:
        relevant = ob_records[:1] if ob_records else []
    if not relevant:
        return np.zeros(8, dtype=np.float32)

    rec = max(relevant, key=lambda r: r.get("t", 0))
    yes_bids = rec.get("yes_bids") or []
    yes_asks = rec.get("yes_asks") or []

    bb  = float(yes_bids[0][0]) if yes_bids else 0.0
    ba  = float(yes_asks[0][0]) if yes_asks else 0.0
    mid = (bb + ba) / 2.0 if (bb > 0 and ba > 0) else 0.5

    spread     = ba - bb if ba > bb else 0.0
    rel_spread = spread / max(mid, 0.01)

    bid_depth = sum(float(b[1]) for b in yes_bids[:5]) if yes_bids else 0.0
    ask_depth = sum(float(a[1]) for a in yes_asks[:5]) if yes_asks else 0.0
    total_d   = bid_depth + ask_depth

    ob_imbalance = (bid_depth - ask_depth) / max(total_d, 1e-6)
    depth_ratio  = bid_depth / max(ask_depth, 1e-6)
    log_bid      = float(np.log1p(bid_depth))
    log_ask      = float(np.log1p(ask_depth))
    tick_pressure = (mid - 0.5) * 2.0

    return np.array([
        spread, rel_spread, ob_imbalance, depth_ratio,
        log_bid, log_ask, mid, tick_pressure,
    ], dtype=np.float32)


def build_model_b_5m_input(
    embedding: np.ndarray,         # [128] Binance Model A embedding
    binance_a_pred: dict,          # from infer_model_a_5m()
    poly_ensemble_pred: dict,      # from Poly 5m ensemble inference
    ob_features: np.ndarray,       # [8] from extract_poly_5m_ob_features()
) -> np.ndarray:
    """Concatenate all features into Model B input vector.

    Returns np.ndarray of shape [145].
    """
    a_feats = np.array([
        binance_a_pred.get("avg_logit", 0.0),
        binance_a_pred.get("pred_yes",  0.5),
        binance_a_pred.get("variance",  0.0),
        binance_a_pred.get("snr",       0.0),
    ], dtype=np.float32)

    poly_feats = np.array([
        poly_ensemble_pred.get("pred_yes",  0.5),
        poly_ensemble_pred.get("avg_logit", 0.0),
        poly_ensemble_pred.get("variance",  0.0),
        poly_ensemble_pred.get("snr",       0.0),
        poly_ensemble_pred.get("entropy",   0.693),
    ], dtype=np.float32)

    return np.concatenate([embedding, a_feats, poly_feats, ob_features]).astype(np.float32)


def load_model_b_5m(artifacts_dir: Path) -> ModelB5mBundle:
    """Load Model B if it exists, else return an untrained bundle."""
    model_path = artifacts_dir / "model_b.pkl"
    platt_path = artifacts_dir / "model_b_platt.json"

    if not model_path.exists():
        return ModelB5mBundle(model=None, is_trained=False)

    try:
        import joblib
        model = joblib.load(model_path)
        platt_a, platt_b = 1.0, 0.0
        if platt_path.exists():
            with platt_path.open() as f:
                pd_ = json.load(f)
            platt_a = max(1.0, float(pd_.get("a", 1.0)))
            platt_b = float(pd_.get("b", 0.0))
        print(f"[model_b_5m] Loaded Model B from {model_path}")
        return ModelB5mBundle(model=model, platt_a=platt_a, platt_b=platt_b, is_trained=True)
    except Exception as e:
        print(f"[model_b_5m] Could not load Model B: {e}")
        return ModelB5mBundle(model=None, is_trained=False)


def infer_model_b_5m(
    bundle: ModelB5mBundle,
    x: np.ndarray,  # [N_MODEL_B_5M_FEATURES]
) -> Optional[float]:
    """Run Model B inference.

    Returns calibrated probability [0, 1], or None if not trained.
    """
    if not bundle.is_trained or bundle.model is None:
        return None
    try:
        prob_raw = float(bundle.model.predict_proba(x.reshape(1, -1))[0, 1])
        # Platt calibration
        logit      = math.log(prob_raw / (1.0 - prob_raw + 1e-9) + 1e-9)
        calibrated = 1.0 / (1.0 + math.exp(-(logit / bundle.platt_a + bundle.platt_b)))
        return float(calibrated)
    except Exception:
        return None
