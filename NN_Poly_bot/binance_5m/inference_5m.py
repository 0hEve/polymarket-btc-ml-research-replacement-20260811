"""
binance_5m/inference_5m.py — Ensemble inference for Binance 5m Model A.

Mirrors hourly/inference_1h.py but for the 5-minute architecture.
Loads the 5-member Model A ensemble on GPU and provides:
    - Single-sample inference (live trading)
    - Batched inference (backtesting, Model B training)

Key invariant: average raw logits across members FIRST, then single Platt transform.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from NN_Poly_bot.hourly.model_a import build_model_a
from NN_Poly_bot.hourly.feature_eng_1h import FEATURE_COLUMNS
from NN_Poly_bot.binance_5m.train_model_a_5m import SEQ_LEN, HIDDEN_DIM, DROPOUT, DROP_PATH_RATE, ENSEMBLE_PLAN_5M


@dataclass
class ModelA5mBundle:
    """Loaded Binance 5m Model A ensemble ready for inference."""
    models:          list[torch.nn.Module]
    platt_a:         float            # >= 1.0
    platt_b:         float
    scaler:          object           # sklearn StandardScaler (or None)
    feature_columns: list[str]
    seq_len:         int = SEQ_LEN
    device:          torch.device = field(
        default_factory=lambda: torch.device("cpu"))


def load_model_a_5m_bundle(
    artifacts_dir: Path,
    device: Optional[torch.device] = None,
) -> ModelA5mBundle:
    """Load all 5 ensemble members + scaler + Platt params from artifacts/binance_5m/.

    Args:
        artifacts_dir: Path to NN_Poly_bot/artifacts/binance_5m/
        device:        torch.device (auto-detected if None: CUDA > CPU)
    """
    import joblib
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Feature columns
    fc_path = artifacts_dir / "feature_columns.json"
    feature_columns = list(FEATURE_COLUMNS)
    if fc_path.exists():
        with fc_path.open() as f:
            feature_columns = json.load(f)
    n_features = len(feature_columns)

    # Platt params
    platt_path = artifacts_dir / "model_a_platt.json"
    platt_a, platt_b = 1.0, 0.0
    if platt_path.exists():
        with platt_path.open() as f:
            pd_ = json.load(f)
        platt_a = max(1.0, float(pd_.get("a", 1.0)))
        platt_b = float(pd_.get("b", 0.0))

    # Scaler
    scaler_path = artifacts_dir / "model_a_scaler.pkl"
    scaler = None
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)

    # Models
    models = []
    for i, plan in enumerate(ENSEMBLE_PLAN_5M):
        arch      = plan["arch"]
        ckpt_path = artifacts_dir / f"model_a_member_{i}.pt"
        if not ckpt_path.exists():
            print(f"[inference_5m] Warning: {ckpt_path} not found, skipping member {i}")
            continue
        state = torch.load(ckpt_path, map_location=device)
        ckpt_hidden = int(state["input_proj.weight"].shape[0])
        if ckpt_hidden != HIDDEN_DIM:
            print(f"[inference_5m] Member {i}: checkpoint hidden_dim={ckpt_hidden} "
                  f"(code default={HIDDEN_DIM}) — using checkpoint size")
        extra = {k: v for k, v in plan.items() if k not in ("arch", "seed")}
        m = build_model_a(arch=arch, input_dim=n_features,
                          hidden_dim=ckpt_hidden, dropout=DROPOUT,
                          drop_path_rate=DROP_PATH_RATE, **extra)
        m.load_state_dict(state)
        m.to(device).eval()
        models.append(m)

    if not models:
        raise RuntimeError(f"No Binance 5m Model A members found in {artifacts_dir}")

    print(f"[inference_5m] Loaded {len(models)} members, "
          f"platt_a={platt_a:.4f}, platt_b={platt_b:.4f}, device={device}")

    return ModelA5mBundle(
        models=models,
        platt_a=platt_a,
        platt_b=platt_b,
        scaler=scaler,
        feature_columns=feature_columns,
        device=device,
    )


def _project_emb(emb: np.ndarray, target_dim: int) -> np.ndarray:
    """Project embedding to target_dim by truncation or zero-padding (last axis)."""
    d = emb.shape[-1]
    if d == target_dim:
        return emb
    if d > target_dim:
        return emb[..., :target_dim]
    pad_shape = emb.shape[:-1] + (target_dim - d,)
    return np.concatenate([emb, np.zeros(pad_shape, dtype=np.float32)], axis=-1)


def infer_model_a_5m(
    bundle: ModelA5mBundle,
    window: np.ndarray,  # [seq_len, n_features] float32 (already scaled)
) -> dict:
    """Run single-sample ensemble inference.

    Returns dict with:
        pred_yes:  float [0, 1]   (Platt-calibrated probability)
        avg_logit: float          (raw pre-Platt average)
        variance:  float          (logit variance across members)
        snr:       float          (|mean_logit| / std_logit)
        entropy:   float          (binary entropy of pred_yes)
    """
    x = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0).to(bundle.device)
    logits_raw: list[float] = []

    with torch.no_grad():
        for m in bundle.models:
            if bundle.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = m(x)
            else:
                out = m(x)
            logits_raw.append(float(out.float().item()))

    arr       = np.array(logits_raw, dtype=np.float64)
    avg_logit = float(arr.mean())
    variance  = float(arr.var())
    std       = float(arr.std())
    snr       = float(abs(avg_logit) / (std + 1e-6))

    platt_a = max(1.0, bundle.platt_a)
    platt_b = bundle.platt_b
    prob    = float(torch.sigmoid(
        torch.tensor(avg_logit / platt_a + platt_b)).item())
    prob    = max(1e-7, min(1.0 - 1e-7, prob))
    entropy = float(-(prob * np.log(prob) + (1.0 - prob) * np.log(1.0 - prob)))

    return {
        "pred_yes":  prob,
        "avg_logit": avg_logit,
        "variance":  variance,
        "snr":       snr,
        "entropy":   entropy,
    }


def get_embeddings_5m(
    bundle: ModelA5mBundle,
    window: np.ndarray,  # [seq_len, n_features] float32 (already scaled)
) -> np.ndarray:
    """Get averaged embeddings from all ensemble members.

    Returns np.ndarray of shape [hidden_dim] (= 128).
    Used by Model B to combine with Polymarket features.
    """
    x = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0).to(bundle.device)
    embs: list[np.ndarray] = []

    with torch.no_grad():
        for m in bundle.models:
            if hasattr(m, "embed"):
                if bundle.device.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        emb = m.embed(x).squeeze(0).float().cpu().numpy()
                else:
                    emb = m.embed(x).squeeze(0).float().cpu().numpy()
                embs.append(_project_emb(emb, HIDDEN_DIM))

    if not embs:
        return np.zeros(HIDDEN_DIM, dtype=np.float32)
    return np.mean(np.stack(embs, axis=0), axis=0)


def infer_batch_5m(
    bundle: ModelA5mBundle,
    windows: np.ndarray,  # [N, seq_len, n_features] float32 (already scaled)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched inference for all N windows.

    Processes all N windows in a single GPU forward pass per member.
    Returns:
        probs:      [N] float32  — Platt-calibrated probabilities
        avg_logits: [N] float32  — raw pre-Platt average logits
        embeddings: [N, 128] float32 — averaged member embeddings
    """
    x = torch.as_tensor(windows, dtype=torch.float32).to(bundle.device)
    N = windows.shape[0]

    all_logits: list[np.ndarray] = []
    all_embs:   list[np.ndarray] = []

    with torch.no_grad():
        for m in bundle.models:
            if bundle.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits   = m(x).squeeze(-1).float().cpu().numpy()
                    raw_embs = (m.embed(x).float().cpu().numpy()
                                if hasattr(m, "embed")
                                else np.zeros((N, HIDDEN_DIM), dtype=np.float32))
            else:
                logits   = m(x).squeeze(-1).float().cpu().numpy()
                raw_embs = (m.embed(x).float().cpu().numpy()
                            if hasattr(m, "embed")
                            else np.zeros((N, HIDDEN_DIM), dtype=np.float32))
            embs = _project_emb(raw_embs, HIDDEN_DIM)
            all_logits.append(logits)
            all_embs.append(embs)

    logits_stack = np.stack(all_logits)      # [members, N]
    embs_stack   = np.stack(all_embs)        # [members, N, 128]
    avg_logits   = logits_stack.mean(axis=0) # [N]
    avg_embs     = embs_stack.mean(axis=0)   # [N, 128]

    platt_a = max(1.0, bundle.platt_a)
    platt_b = bundle.platt_b
    probs   = 1.0 / (1.0 + np.exp(-(avg_logits / platt_a + platt_b)))
    probs   = np.clip(probs, 1e-7, 1.0 - 1e-7).astype(np.float32)

    return probs, avg_logits.astype(np.float32), avg_embs.astype(np.float32)
