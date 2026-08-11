from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class InferenceBundle:
    models: list[torch.nn.Module]
    platt_a: float                        # Platt scaling divisor (>= 1.0, never sharpen)
    target_type: str
    seq_len: int
    feature_columns: list[str]
    scaler: object
    meta_learner: object = None           # XGBClassifier or None
    meta_feature_cols: list[str] = None   # side-feature names for meta-learner
    snr_threshold: float = 0.0            # 0.0 = disabled
    platt_b: float = 0.0                  # Platt bias offset


@dataclass
class PredictionResult:
    pred_yes: float
    entropy: float
    divergence: float
    sizing_factor: float
    snr: float = 0.0
    variance: float = 0.0


def compute_snr(logits_list: list[float]) -> float:
    """Signal-to-noise ratio of ensemble logits: |mean| / (std + eps).

    High SNR -> members agree on magnitude and direction.
    Low SNR  -> members disagree; signal is noisy.
    """
    if len(logits_list) < 2:
        return float("inf") if logits_list else 0.0
    arr = np.array(logits_list, dtype=np.float64)
    return float(abs(arr.mean()) / (arr.std() + 1e-6))


def infer_window(bundle: InferenceBundle, window: np.ndarray, current_yes_price: float, time_elapsed_frac: float = 0.0, btc_return_30: float = 0.0) -> PredictionResult:
    """Run ensemble inference matching backtester averaging order.

    Parity fix: average raw logits across models FIRST, then apply single
    Platt transform sigmoid(avg_logit / platt_a + platt_b).
    Previous implementation applied sigmoid per-model then averaged probs —
    gives different results due to Jensen's inequality (Jensen's gives lower
    variance and more extreme predictions).
    """
    x = torch.as_tensor(window, dtype=torch.float32).unsqueeze(0)
    logits_raw: list[float] = []
    sizing: list[float] = []

    with torch.no_grad():
        for m in bundle.models:
            out = m(x)
            if isinstance(out, tuple):
                logit, sf = out
                sizing.append(float(sf.detach().float().item()))
            else:
                logit = out
            logits_raw.append(float(logit.detach().float().item()))

    # SNR and variance computed from raw (un-scaled) logits.
    snr = compute_snr(logits_raw)
    variance = float(np.var(logits_raw)) if len(logits_raw) > 1 else 0.0

    # Average logits first, then apply single Platt transform (matches backtester).
    avg_logit = float(np.mean(logits_raw))
    platt_a = max(1.0, float(bundle.platt_a))
    platt_b = float(bundle.platt_b)

    # --- Meta-learner path ---
    if bundle.meta_learner is not None and bundle.meta_feature_cols is not None:
        consensus_margin = 2.0 * abs(current_yes_price - 0.5)
        meta_input = np.array(
            logits_raw + [current_yes_price, variance, snr, time_elapsed_frac,
                          btc_return_30, consensus_margin],
            dtype=np.float32,
        ).reshape(1, -1)
        try:
            p = float(bundle.meta_learner.predict_proba(meta_input)[0, 1])
        except Exception:
            p = float(torch.sigmoid(torch.tensor(avg_logit / platt_a + platt_b)).item())
    else:
        p = float(torch.sigmoid(torch.tensor(avg_logit / platt_a + platt_b)).item())

    p_clip = max(1e-7, min(1.0 - 1e-7, p))
    entropy = float(-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip)))
    return PredictionResult(
        pred_yes=p,
        entropy=entropy,
        divergence=abs(current_yes_price - p),
        sizing_factor=float(np.mean(sizing)) if sizing else 1.0,
        snr=snr,
        variance=variance,
    )
