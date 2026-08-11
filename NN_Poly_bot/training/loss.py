"""
training/loss.py — Composite loss and temperature-scaling utilities.

Extracted from train.py (Phase 1 refactor).  All functions are importable
by train.py and any future training scripts without re-defining them.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Composite loss: Focal-BCE + Return-weighted BCE
# ---------------------------------------------------------------------------

def payoff_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    prices: torch.Tensor,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """BCE weighted by payoff asymmetry at each price level.

    At price 0.80: losing costs $0.80/share but winning only $0.20.
    Wrong predictions at high asymmetry prices get proportionally higher weight.
    This trains the model to be more accurate at prices where mistakes are costly.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    # price_for_target: entry price for the side being predicted
    price_for_target = torch.where(targets > 0.5, prices, 1.0 - prices)
    # asymmetry: at price 0.80, asymmetry = 0.80 / 0.20 = 4.0
    asymmetry = price_for_target / (1.0 - price_for_target + 1e-6)
    is_wrong = (probs.gt(0.5) != targets.gt(0.5)).float()
    weight = 1.0 + is_wrong * torch.clamp(asymmetry - 1.0, 0.0, 5.0)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_weight = (1.0 - pt).pow(focal_gamma)
    return (weight * focal_weight * bce).mean()


def composite_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float,
    focal_gamma: float = 1.5,
    return_weight_frac: float = 0.3,
    cost_aware_lambda: float = 0.0,
    cost_aware_fee_threshold: float = 0.04,
    payoff_aware_lambda: float = 0.0,
    prices: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Composite loss = focal_frac * Focal-BCE
                   + return_weight_frac * Return-weighted BCE
                   + cost_aware_lambda * Margin-penalty
                   + payoff_aware_lambda * Payoff-weighted BCE (Phase 3).

    - Focal-BCE: reduces weight on easy samples, focuses on uncertain 50/50 markets.
    - Return-weighted BCE: weights by |label - 0.5|*2 (decisive outcomes get more gradient).
    - Margin penalty (Tier 4): penalizes predictions in the fee dead zone where
      |pred - 0.5| < fee_threshold. Wrong predictions in fee zone get 2x penalty.
    - Payoff-weighted BCE (Phase 3): weights wrong predictions by payoff asymmetry at their price.
      At price 0.80, being wrong costs 4x as much as being wrong at 0.50. prices tensor required.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weight_mask = torch.where(targets > 0.5, pos_weight, 1.0)
    bce = bce * weight_mask

    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_weight = (1.0 - pt).pow(focal_gamma)
    focal_loss = (focal_weight * bce).mean()

    outcome_weight = (targets - 0.5).abs() * 2.0
    outcome_weight = outcome_weight.clamp(min=0.2)
    return_weighted_loss = (outcome_weight * bce).mean()

    focal_frac = 1.0 - return_weight_frac
    total = focal_frac * focal_loss + return_weight_frac * return_weighted_loss

    if cost_aware_lambda > 0.0:
        margin = (probs - 0.5).abs()
        margin_deficit = torch.relu(cost_aware_fee_threshold - margin)
        is_wrong = (probs.gt(0.5) != targets.gt(0.5)).float()
        margin_weight = 1.0 + is_wrong
        margin_penalty = (margin_weight * margin_deficit.pow(2)).mean()
        total = total + cost_aware_lambda * margin_penalty

    if payoff_aware_lambda > 0.0 and prices is not None:
        pw_loss = payoff_weighted_bce(logits, targets, prices, focal_gamma=focal_gamma)
        total = total + payoff_aware_lambda * pw_loss

    return total


# Keep old private name as alias so train.py still works during the transition.
_composite_loss = composite_loss


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------

def fit_temperature_scaling(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Fit temperature T by minimising NLL on validation logits (from a DataLoader).
    Returns fitted T (T > 1 means overconfident, T < 1 means underconfident).
    """
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logit = model(xb)
            else:
                logit = model(xb)
            _logit = logit[0] if isinstance(logit, tuple) else logit
            all_logits.append(_logit.detach().float().cpu().view(-1))
            all_labels.append(yb.view(-1))
    logits_cat = torch.cat(all_logits)
    labels_cat = torch.cat(all_labels)
    T = fit_temperature_scaling_from_tensors(logits_cat, labels_cat)
    print(f"[train] Temperature scaling: T={T:.4f} (>1=overconfident, <1=underconfident)")
    return T


def fit_temperature_scaling_from_tensors(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
) -> float:
    """Fit temperature T from pre-computed logit and label tensors.

    Floor raised to 1.0: NNs are almost always overconfident, never underconfident.
    T < 1.0 (sharpening) causes Kelly to size at position cap on every trade.
    """
    temperature = torch.nn.Parameter(torch.ones(1))
    opt_t = torch.optim.LBFGS([temperature], lr=0.01, max_iter=100)
    bce = nn.BCEWithLogitsLoss()

    def eval_closure():
        opt_t.zero_grad()
        scaled_logits = all_logits / temperature.clamp(min=1.0, max=10.0)
        loss = bce(scaled_logits, all_labels)
        loss.backward()
        return loss

    opt_t.step(eval_closure)
    T = float(temperature.item())
    return max(1.0, min(10.0, T))


def fit_platt_scaling(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
) -> dict:
    """Fit Platt scaling (a, b) on pre-computed logit/label tensors.

    Transform: calibrated_prob = sigmoid(logit / a + b)
    a >= 1.0: never sharpen (sharpening causes Kelly to max-size on every trade).
    b: bias term to correct systematic over/under-prediction.

    Returns: {"mode": "platt", "a": float, "b": float, "temperature": float}
    The "temperature" key equals a for backward compat with callers that read it.
    """
    a = torch.nn.Parameter(torch.ones(1))
    b = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([a, b], lr=0.1, max_iter=200)
    bce = nn.BCEWithLogitsLoss()

    def eval_closure():
        opt.zero_grad()
        a_c = a.clamp(min=1.0, max=20.0)
        b_c = b.clamp(min=-2.0, max=2.0)
        scaled = all_logits / a_c + b_c
        loss = bce(scaled, all_labels)
        loss.backward()
        return loss

    opt.step(eval_closure)
    a_val = float(a.clamp(min=1.0, max=20.0).item())
    b_val = float(b.clamp(min=-2.0, max=2.0).item())
    print(f"[train] Platt scaling: a={a_val:.4f}, b={b_val:.4f} "
          f"(>1=overconfident/b>0=positive-biased)")
    return {"mode": "platt", "a": a_val, "b": b_val, "temperature": a_val}


# Private aliases for backward compat.
_fit_temperature_scaling = fit_temperature_scaling
_fit_temperature_scaling_from_tensors = fit_temperature_scaling_from_tensors
