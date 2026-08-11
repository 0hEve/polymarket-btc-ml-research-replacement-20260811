"""
hourly/inference_1h.py — Ensemble inference for Model A.

Mirrors core/inference.py but adapted for the hourly architecture.
Loads the 5-member Model A ensemble and runs inference on a feature window.

Key invariant (same as core/inference.py invariant #6):
    Average raw logits across members FIRST, then single Platt transform.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from NN_Poly_bot.hourly.model_a import build_model_a, ENSEMBLE_PLAN
from NN_Poly_bot.hourly.feature_eng_1h import N_FEATURES, FEATURE_COLUMNS
from NN_Poly_bot.hourly.train_model_a import SEQ_LEN, HIDDEN_DIM, DROPOUT


@dataclass
class ModelABundle:
    """Loaded Model A ensemble ready for inference."""
    models:         list[torch.nn.Module]
    platt_a:        float                # >= 1.0
    platt_b:        float
    scaler:         object               # sklearn StandardScaler
    feature_columns: list[str]
    seq_len:        int = SEQ_LEN
    device:         torch.device = field(default_factory=lambda: torch.device("cpu"))


def load_model_a_bundle(artifacts_dir: Path, device: Optional[torch.device] = None) -> ModelABundle:
    """Load all 5 ensemble members + scaler + Platt params from artifacts/hourly/.

    Args:
        artifacts_dir: Path to NN_Poly_bot/artifacts/hourly/
        device:        torch.device (auto-detected if None)
    """
    import joblib
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load feature columns
    fc_path = artifacts_dir / "feature_columns.json"
    feature_columns = FEATURE_COLUMNS
    if fc_path.exists():
        with fc_path.open() as f:
            feature_columns = json.load(f)

    n_features = len(feature_columns)

    # Load Platt params
    platt_path = artifacts_dir / "model_a_platt.json"
    platt_a, platt_b = 1.0, 0.0
    if platt_path.exists():
        with platt_path.open() as f:
            pd = json.load(f)
        platt_a = max(1.0, float(pd.get("a", 1.0)))
        platt_b = float(pd.get("b", 0.0))

    # Load scaler
    scaler_path = artifacts_dir / "model_a_scaler.pkl"
    scaler = None
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)

    # Load models
    models = []
    for i, plan in enumerate(ENSEMBLE_PLAN):
        arch      = plan["arch"]
        ckpt_path = artifacts_dir / f"model_a_member_{i}.pt"
        if not ckpt_path.exists():
            print(f"[inference_1h] Warning: {ckpt_path} not found, skipping member {i}")
            continue
        m = build_model_a(arch=arch, input_dim=n_features, hidden_dim=HIDDEN_DIM, dropout=DROPOUT)
        state = torch.load(ckpt_path, map_location=device)
        m.load_state_dict(state)
        m.to(device).eval()
        models.append(m)

    if not models:
        raise RuntimeError(f"No Model A members found in {artifacts_dir}")

    print(f"[inference_1h] Loaded {len(models)} members, platt_a={platt_a:.4f}, platt_b={platt_b:.4f}")

    return ModelABundle(
        models=models,
        platt_a=platt_a,
        platt_b=platt_b,
        scaler=scaler,
        feature_columns=feature_columns,
        device=device,
    )


def infer_model_a(
    bundle: ModelABundle,
    window: np.ndarray,           # [seq_len, n_features] float32 (already scaled)
) -> dict:
    """Run ensemble inference on a feature window.

    Returns dict with:
        pred_yes:   float [0, 1]
        avg_logit:  float (raw, pre-Platt)
        variance:   float (logit variance across members)
        snr:        float (|mean_logit| / std_logit)
        entropy:    float (binary entropy of pred_yes)
    """
    x = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0).to(bundle.device)
    logits_raw: list[float] = []

    with torch.no_grad():
        for m in bundle.models:
            out   = m(x)
            logit = float(out.item())
            logits_raw.append(logit)

    arr      = np.array(logits_raw, dtype=np.float64)
    avg_logit = float(arr.mean())
    variance  = float(arr.var())
    std       = float(arr.std())
    snr       = float(abs(avg_logit) / (std + 1e-6))

    platt_a   = max(1.0, bundle.platt_a)
    platt_b   = bundle.platt_b
    prob      = float(torch.sigmoid(torch.tensor(avg_logit / platt_a + platt_b)).item())
    prob      = max(1e-7, min(1.0 - 1e-7, prob))
    entropy   = float(-(prob * np.log(prob) + (1.0 - prob) * np.log(1.0 - prob)))

    return {
        "pred_yes":  prob,
        "avg_logit": avg_logit,
        "variance":  variance,
        "snr":       snr,
        "entropy":   entropy,
    }


def get_embeddings(bundle: ModelABundle, window: np.ndarray) -> np.ndarray:
    """Get averaged embeddings from all ensemble members.

    Returns np.ndarray of shape [hidden_dim] (= 128 by default).
    Used by Model B to combine with Polymarket OB features.
    """
    x = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0).to(bundle.device)
    embs: list[np.ndarray] = []

    with torch.no_grad():
        for m in bundle.models:
            if hasattr(m, "embed"):
                emb = m.embed(x).squeeze(0).float().cpu().numpy()
                embs.append(emb)

    if not embs:
        return np.zeros(HIDDEN_DIM, dtype=np.float32)
    return np.mean(np.stack(embs, axis=0), axis=0)
