"""
hourly/train_model_a.py — Training pipeline for Model A (Binance Foundation).

Usage:
    python -m NN_Poly_bot.hourly.train_model_a [--parquet PATH] [--out-dir PATH]
    python -m NN_Poly_bot.hourly.train_model_a --small-run   # quick test on 1000 hours

Data split (chronological, purged):
    Train  77% | Embargo 300h | Val 11% | Embargo 100h | Test ~9%

Ensemble (5 members):
    0: tcn_transformer  seed=42
    1: tcn_transformer  seed=1042
    2: tcn_transformer  seed=2042
    3: pure_tcn_deep    seed=42
    4: pure_transformer seed=42

Time-weighted Focal-BCE loss:
    weight(step) = (1 - step / n_steps) ^ 2   -- early predictions matter most
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path

# ── Linux/Arch compatibility & performance ────────────────────────────────────
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import joblib
import numpy as np
import torch

import logging as _logging
_logging.getLogger("torch._inductor.utils").setLevel(_logging.ERROR)

try:
    import triton.runtime.build as _trb
    _orig_trb_build = _trb._build
    def _quiet_trb_build(name, src, srcdir, library_dirs, include_dirs, libraries, ccflags):
        return _orig_trb_build(name, src, srcdir, library_dirs, include_dirs, libraries, ccflags + ["-w"])
    _trb._build = _quiet_trb_build
except ImportError:
    pass
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from NN_Poly_bot.config.env import load_config
from NN_Poly_bot.hourly.feature_eng_1h import FEATURE_COLUMNS, N_STEPS
from NN_Poly_bot.hourly.model_a import build_model_a, ENSEMBLE_PLAN
from NN_Poly_bot.training.loss import fit_platt_scaling


# ── Constants ─────────────────────────────────────────────────────────────────

SEQ_LEN: int   = 48     # 48 × 10s = 8 minutes of context per window
N_FEATURES: int = len(FEATURE_COLUMNS)  # 40
HIDDEN_DIM: int = 128      # 3.2× expansion of 40 features — sufficient for binary classification
DROPOUT: float  = 0.35     # matches 5m: prevents co-adaptation on overlapping windows
DROP_PATH_RATE: float = 0.15  # stochastic depth: randomly skip entire residual paths

EMBARGO_TRAIN_VAL: int = 300  # hours
EMBARGO_VAL_TEST:  int = 100  # hours

# CachyOS BORE-EEVDF scheduler makes fork() essentially free — max out workers
NUM_WORKERS: int = min(6, max(0, (os.cpu_count() or 4) - 2))
VRAM_CAP_GB: float = 8.0    # cap GPU memory usage (matches 5m trainer)

MAX_EPOCHS: int   = 120    # 120 allows OneCycleLR to complete full cosine decay before early stopping
BATCH_SIZE: int   = 1024
LR: float         = 7e-5    # tuned from 5m curves: best val found at LR ~5e-5
WEIGHT_DECAY: float = 0.02
PATIENCE: int     = 20
OVERFIT_WINDOW: int = 15
LABEL_SMOOTH: float = 0.05    # light smoothing: hard-binary task needs minimal ambiguity
FOCAL_GAMMA: float = 0.0
MAX_TRAIN_TIME_FRAC: float = 0.50

# Stride 8 reduces near-duplicate overlapping windows (matches 5m pipeline)
WINDOW_STRIDE: int = 8
FEATURE_MASK_FRAC: float = 0.10
NOISE_STD: float = 0.005
MIXUP_ALPHA: float = 0.2
SWA_START_FRAC: float = 0.75

# Polymarket profitability simulation (post-training evaluation)
POLY_FEE         = 0.005   # taker fee ≈ 0.5% of invested at market price=0.50
POLY_EDGE_THRESH = 0.06    # minimum |prob - 0.50| to enter trade (mirrors paper_trader)


# ── Dataset ───────────────────────────────────────────────────────────────────

class HourlyWindowDataset(Dataset):
    """Sliding-window dataset with time-weighted samples.

    For each hour, creates windows at every eval step up to
    int(max_train_time_frac * n_steps). Each window is the last
    seq_len steps before (and including) the current step.

    Features and labels are promoted to share_memory_() tensors so
    DataLoader workers access them zero-copy via Linux /dev/shm —
    no CoW faults, no pickling, correct memory accounting in htop.
    """

    def __init__(
        self,
        features: np.ndarray,  # [N_hours, N_steps, N_features] float32
        labels: np.ndarray,    # [N_hours] float32 (0 or 1)
        seq_len: int = SEQ_LEN,
        max_train_time_frac: float = MAX_TRAIN_TIME_FRAC,
        n_steps: int = N_STEPS,
        include_time_weights: bool = True,
        window_stride: int = WINDOW_STRIDE,
    ):
        self.seq_len    = seq_len
        self.n_steps    = n_steps
        self.include_tw = include_time_weights

        # Promote to shared-memory tensors for zero-copy multi-worker access
        feat_t  = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        label_t = torch.from_numpy(np.ascontiguousarray(labels,   dtype=np.float32))
        try:
            self.features = feat_t.share_memory_()
            self.labels   = label_t.share_memory_()
        except Exception:
            self.features = feat_t    # fallback: workers pickle (slower but functional)
            self.labels   = label_t

        max_step  = int(max_train_time_frac * n_steps)
        n_hours   = len(features)

        steps         = np.arange(seq_len, max_step + 1, window_stride, dtype=np.int32)
        steps_per_win = len(steps)
        wgt_steps     = (1.0 - steps.astype(np.float32) / n_steps) ** 2

        idx_win = np.repeat(np.arange(n_hours, dtype=np.int32), steps_per_win)
        idx_stp = np.tile(steps, n_hours)
        idx_wgt = np.tile(wgt_steps, n_hours)

        iw  = torch.from_numpy(idx_win)
        is_ = torch.from_numpy(idx_stp)
        ig  = torch.from_numpy(idx_wgt)
        try:
            self._idx_win = iw.share_memory_()
            self._idx_stp = is_.share_memory_()
            self._idx_wgt = ig.share_memory_()
        except Exception:
            self._idx_win = iw
            self._idx_stp = is_
            self._idx_wgt = ig

    def __len__(self) -> int:
        return len(self._idx_win)

    def __getitem__(self, idx: int):
        h  = int(self._idx_win[idx])
        s  = int(self._idx_stp[idx])
        tw = self._idx_wgt[idx]

        # Slice directly from shared tensor — zero-copy view
        win = self.features[h, max(0, s - self.seq_len): s]
        if win.shape[0] < self.seq_len:
            pad = torch.zeros(self.seq_len - win.shape[0], win.shape[1])
            win = torch.cat([pad, win], dim=0)
        y = self.labels[h]
        if self.include_tw:
            return win, y, tw
        return win, y


# ── Focal-BCE with time weighting ─────────────────────────────────────────────

def time_weighted_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    time_weights: torch.Tensor,
    gamma: float = FOCAL_GAMMA,
    label_smoothing: float = LABEL_SMOOTH,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    # Label smoothing
    smooth_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing

    bce = F.binary_cross_entropy_with_logits(
        logits.squeeze(-1),
        smooth_targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    probs = torch.sigmoid(logits.squeeze(-1))
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_weight = (1.0 - pt).pow(gamma)

    loss = focal_weight * bce * time_weights
    return loss.mean()


# ── Data loading helpers ───────────────────────────────────────────────────────

def _load_parquet_arrays(parquet_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load parquet -> (features [N,120,40], labels [N], unix_ts [N])."""
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    df = df.sort_values("unix_ts").reset_index(drop=True)

    def _deser(b: bytes) -> np.ndarray:
        return np.frombuffer(b, dtype=np.float32).reshape(N_STEPS, N_FEATURES)

    features = np.stack(df["features"].apply(_deser).values)  # [N, 120, 40]
    labels   = df["label"].values.astype(np.float32)
    unix_ts  = df["unix_ts"].values.astype(np.int64)
    return features, labels, unix_ts


def _chronological_split(
    n: int,
    embargo_train_val: int = EMBARGO_TRAIN_VAL,
    embargo_val_test: int  = EMBARGO_VAL_TEST,
) -> dict[str, np.ndarray]:
    """Compute train/val/test indices with embargo gaps."""
    test_n  = max(1, int(n * 0.09))
    val_n   = max(1, int(n * 0.11))
    emb2    = min(embargo_val_test, n // 20)
    emb1    = min(embargo_train_val, n // 10)
    test_end   = n
    test_start = test_end - test_n
    val_end    = test_start - emb2
    val_start  = val_end - val_n
    train_end  = val_start - emb1
    train_start= 0

    if train_end < 10:
        # Fallback for very small datasets
        train_end = max(10, int(n * 0.70))
        val_start = train_end + 5
        val_end   = val_start + max(5, int(n * 0.15))
        test_start= val_end + 2
        test_end  = n

    return {
        "train": np.arange(max(0, train_start), min(n, train_end)),
        "val":   np.arange(max(0, val_start),   min(n, val_end)),
        "test":  np.arange(max(0, test_start),  min(n, test_end)),
    }


# ── Scaler fitting ────────────────────────────────────────────────────────────

def fit_scaler(features_train: np.ndarray) -> StandardScaler:
    """Fit StandardScaler on train split. Input shape: [N_hours, N_steps, N_features]."""
    flat = features_train.reshape(-1, N_FEATURES)
    scaler = StandardScaler()
    scaler.fit(flat)
    return scaler


def _balanced_accuracy(preds: np.ndarray, trues: np.ndarray) -> float:
    """Macro-average recall (balanced accuracy) for binary classification."""
    preds = np.asarray(preds, dtype=bool)
    trues = np.asarray(trues, dtype=bool)
    pos_mask = trues
    neg_mask = ~trues
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return float((preds == trues).mean())
    recall_pos = float((preds[pos_mask]).mean())
    recall_neg = float((~preds[neg_mask]).mean())
    return (recall_pos + recall_neg) / 2.0


def _simulate_poly_ev(
    probs: np.ndarray,
    trues: np.ndarray,
    entry: float = 0.50,
    edge: float = POLY_EDGE_THRESH,
    fee: float = POLY_FEE,
) -> tuple[float, int, float]:
    """Simulate Polymarket expected P&L per trade assuming market price = `entry`.

    Only enters when |prob - entry| > edge (mirrors paper_trader conviction filter).
    Returns (mean_ev_per_trade, n_trades, trade_rate).
    """
    evs: list[float] = []
    for p, label in zip(probs, trues):
        if p > entry + edge:
            evs.append(float(label) - entry - fee)
        elif p < entry - edge:
            evs.append(float(not bool(label)) - (1.0 - entry) - fee)
    mean_ev    = float(np.mean(evs)) if evs else 0.0
    trade_rate = len(evs) / max(len(probs), 1)
    return mean_ev, len(evs), trade_rate


def apply_scaler(features: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """Apply scaler to features of shape [N, N_steps, N_features]."""
    N, S, F = features.shape
    flat    = features.reshape(-1, F)
    scaled  = scaler.transform(flat).reshape(N, S, F)
    return scaled.astype(np.float32)


# ── Training loop ─────────────────────────────────────────────────────────────

def _feature_masking(x: torch.Tensor, mask_frac: float = FEATURE_MASK_FRAC) -> torch.Tensor:
    if mask_frac > 0:
        mask = torch.bernoulli(torch.full_like(x, 1.0 - mask_frac))
        x = x * mask
    return x

def _mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    tw: torch.Tensor,
    alpha: float = MIXUP_ALPHA,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if alpha <= 0:
        return x, y, tw
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1.0 - lam)
    idx = torch.randperm(x.size(0), device=x.device)
    x_mixed  = lam * x + (1.0 - lam) * x[idx]
    y_mixed  = lam * y + (1.0 - lam) * y[idx]
    tw_mixed = lam * tw + (1.0 - lam) * tw[idx]
    return x_mixed, y_mixed, tw_mixed

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler_amp: torch.cuda.amp.GradScaler | None,
    pos_weight: torch.Tensor,
    use_amp: bool = False,
    use_mixup: bool = True,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for x, y, tw in loader:
        x  = x.to(device,  non_blocking=True)
        y  = y.to(device,  non_blocking=True)
        tw = tw.to(device, non_blocking=True)

        x = x.nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

        x = _feature_masking(x) + torch.randn_like(x) * NOISE_STD
        if use_mixup:
            x, y, tw = _mixup_batch(x, y, tw)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss   = time_weighted_focal_bce(logits, y, tw, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                continue
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
        else:
            logits = model(x)
            loss   = time_weighted_focal_bce(logits, y, tw, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)

def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
    use_amp: bool = False,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    with torch.no_grad():
        for x, y, tw in loader:
            x  = x.to(device,  non_blocking=True)
            y  = y.to(device,  non_blocking=True)
            tw = tw.to(device, non_blocking=True)
            x  = x.nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(x)
            else:
                logits = model(x)
            batch_loss = time_weighted_focal_bce(
                logits, y, tw, pos_weight=pos_weight).item()
            if not math.isfinite(batch_loss):
                continue
            total_loss += batch_loss
            n_batches += 1
    return total_loss / max(n_batches, 1)

OVERFIT_MIN_RISE: float = 0.008


def _worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker independently for reproducibility."""
    seed = (torch.initial_seed() + worker_id) % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def train_single_member(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    device: torch.device,
    out_path: Path,
    ckpt_path_epoch: Path,
    seed: int = 42,
    max_epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    force_retrain: bool = False,
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    _loader_kw = dict(
        pin_memory=(device.type == "cuda"),
        num_workers=NUM_WORKERS,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=(4 if NUM_WORKERS > 0 else None),
        worker_init_fn=_worker_init_fn,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size,     shuffle=True,  **_loader_kw)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size * 2, shuffle=False, **_loader_kw)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps     = steps_per_epoch * max_epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=0.15,       # 15% warmup — longer ramp finds stable basin before decay
        anneal_strategy="cos",
        div_factor=25.0,      # initial_lr = max_lr / 25
        final_div_factor=300, # final_lr   = max_lr / (25 * 300)
    )

    # Fast pos_frac from shared tensor — avoids O(N) Python iteration over dataset
    pos_frac   = float(train_dataset.labels.float().mean().clamp(0.05, 0.95).item())
    pos_weight = torch.tensor([(1.0 - pos_frac) / pos_frac], dtype=torch.float32).to(device)

    use_amp    = device.type == "cuda"
    scaler_amp = torch.amp.GradScaler("cuda") if use_amp else None

    swa_start_epoch = max(1, int(max_epochs * SWA_START_FRAC))
    swa_model = torch.optim.swa_utils.AveragedModel(model)
    swa_active = False

    best_val_loss  = float("inf")
    no_improve     = 0
    val_history:   list[float] = []
    train_history: list[float] = []
    start_epoch = 1

    if not force_retrain and ckpt_path_epoch.exists():
        ckpt = torch.load(ckpt_path_epoch, map_location=device)
        _raw_sd = ckpt["model"]
        if any(k.startswith("_orig_mod.") for k in _raw_sd):
            _raw_sd = {k.removeprefix("_orig_mod."): v for k, v in _raw_sd.items()}
        model.load_state_dict(_raw_sd)
        optimizer.load_state_dict(ckpt["optimizer"])
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception:
            pass
        best_val_loss  = ckpt["best_val_loss"]
        no_improve     = ckpt["no_improve"]
        val_history    = ckpt["val_history"]
        train_history  = ckpt.get("train_history", [])
        start_epoch    = ckpt["epoch"] + 1

        if "swa_model" in ckpt:
            try:
                swa_model.load_state_dict(ckpt["swa_model"])
                swa_active = ckpt.get("swa_active", False)
            except Exception:
                pass
        print(f"  Resuming from epoch {start_epoch} (best_val={best_val_loss:.4f})")

    if hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")

    for epoch in range(start_epoch, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, device,
                                 optimizer, scaler_amp, pos_weight, use_amp,
                                 use_mixup=True, scheduler=scheduler)

        val_loss = eval_epoch(model, val_loader, device,
                              pos_weight, use_amp)
        val_history.append(val_loss)

        train_history.append(train_loss)
        print(f"  epoch {epoch:3d}: train={train_loss:.4f} val={val_loss:.4f}"
              f"  lr={optimizer.param_groups[0]['lr']:.2e}"
              f"{'  [SWA]' if swa_active else ''}")

        if epoch >= swa_start_epoch:
            if not swa_active:
                print(f"  [SWA] Starting stochastic weight averaging at epoch {epoch}")
                swa_active = True
            swa_model.update_parameters(model)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve    = 0
            _sd = (model._orig_mod.state_dict()
                   if hasattr(model, "_orig_mod") else model.state_dict())
            torch.save(_sd, out_path)
        else:
            no_improve += 1

        _sd_epoch = (model._orig_mod.state_dict()
                     if hasattr(model, "_orig_mod") else model.state_dict())
        ckpt_dict = {
            "epoch":         epoch,
            "model":         _sd_epoch,
            "optimizer":     optimizer.state_dict(),
            "scheduler":     scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "no_improve":    no_improve,
            "val_history":   val_history,
            "train_history": train_history,
            "swa_active":    swa_active,
        }
        if swa_active:
            ckpt_dict["swa_model"] = swa_model.state_dict()
        torch.save(ckpt_dict, ckpt_path_epoch)

        warmup_end_epoch = int(max_epochs * 0.10) + 10  # e.g., epoch 22 for 120 total epochs
        exploration_phase = int(max_epochs * 0.50)  # disable aggressive detectors during primary LR cycle

        if epoch > warmup_end_epoch and no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break

        if epoch > exploration_phase and len(val_history) >= OVERFIT_WINDOW:
            recent = val_history[-OVERFIT_WINDOW:]
            if (all(recent[i] < recent[i + 1] for i in range(OVERFIT_WINDOW - 1))
                    and recent[-1] - recent[0] >= OVERFIT_MIN_RISE):
                print(f"  Overfitting detected at epoch {epoch}: val loss rose "
                      f"for {OVERFIT_WINDOW} consecutive epochs -- stopping.")
                break

        if epoch > exploration_phase and len(train_history) >= 5 and no_improve >= 8:
            best_recent_train = min(train_history[-5:])
            if best_recent_train > 0 and val_loss > best_recent_train * 2.0:
                print(f"  [overfit] val/train ratio={val_loss/best_recent_train:.2f} "
                      f"at epoch {epoch} -- stopping early.")
                break

    if swa_active:
        print("  [SWA] Saving SWA-averaged model weights...")
        swa_sd = {}
        for k, v in swa_model.state_dict().items():
            if k == "n_averaged":
                continue
            clean_k = k.removeprefix("module.").removeprefix("_orig_mod.")
            swa_sd[clean_k] = v
        if swa_sd:
            torch.save(swa_sd, out_path)
            print(f"  [SWA] Saved SWA-averaged model as {out_path.name}")

    if ckpt_path_epoch.exists():
        ckpt_path_epoch.unlink()
    del train_loader, val_loader, train_dataset, val_dataset
    gc.collect()
    gc.collect()  # second pass clears cyclic refs to shared-memory tensors

    return best_val_loss


# ── Accuracy-by-timestep evaluation ─────────────────────────────────────────

def evaluate_accuracy_by_timestep(
    model: nn.Module,
    features: np.ndarray,   # [N, 120, 40] scaled
    labels: np.ndarray,     # [N]
    device: torch.device,
    seq_len: int = SEQ_LEN,
    n_steps: int = N_STEPS,
    checkpoints: list[float] | None = None,
) -> dict[str, dict]:
    """Report balanced accuracy + simulated Poly EV at specific fractions of the hour."""
    if checkpoints is None:
        checkpoints = [0.10, 0.25, 0.50, 0.75, 1.0]

    model.eval()
    results = {}
    for frac in checkpoints:
        step = min(int(frac * n_steps), n_steps - 1)
        step = max(step, seq_len)

        probs_list: list[float] = []
        for i in range(len(features)):
            win = features[i, max(0, step - seq_len): step]
            if win.shape[0] < seq_len:
                pad = np.zeros((seq_len - win.shape[0], win.shape[1]), dtype=np.float32)
                win = np.concatenate([pad, win], axis=0)
            x = torch.as_tensor(win, dtype=torch.float32).unsqueeze(0).to(device)
            x = x.nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
            with torch.no_grad():
                logit = model(x)
            probs_list.append(float(torch.sigmoid(logit).item()))

        probs_arr = np.array(probs_list, dtype=np.float32)
        trues_arr = np.array(labels > 0.5, dtype=bool)
        preds_arr = probs_arr > 0.5
        bal_acc = _balanced_accuracy(preds_arr, trues_arr)
        ev, n_trades, trade_rate = _simulate_poly_ev(probs_arr, trues_arr)
        results[f"at_{int(frac*100)}pct"] = {
            "bal_acc":    round(bal_acc,    4),
            "ev":         round(ev,         5),
            "n_trades":   n_trades,
            "trade_rate": round(trade_rate, 3),
        }

    return results


# ── Main training entry point ─────────────────────────────────────────────────

def train_model_a_ensemble(
    parquet_path: Path,
    out_dir: Path,
    max_epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    small_run: bool = False,
    force_retrain: bool = False,
) -> None:
    """Train the full 5-member Model A ensemble."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Ampere+ TF32: ~2× matmul throughput with negligible precision loss ─
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    # ── Cap VRAM usage (prevents OOM on 8 GB cards) ────────────────────
    if device.type == "cuda":
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        cap_fraction  = min(VRAM_CAP_GB / total_vram_gb, 0.95)
        torch.cuda.set_per_process_memory_fraction(cap_fraction)
        print(f"[train_model_a] device={device} (VRAM cap: {VRAM_CAP_GB:.0f}GB "
              f"/ {total_vram_gb:.0f}GB = {cap_fraction*100:.0f}%)")
    else:
        print(f"[train_model_a] device={device}")
    print(f"[train_model_a] parquet={parquet_path}")

    # ── Load data ────────────────────────────────────────────────────────────
    print("[train_model_a] Loading parquet...")
    features, labels, unix_ts = _load_parquet_arrays(parquet_path)
    n = len(features)
    print(f"[train_model_a] {n} hours loaded. Label distribution: {labels.mean():.3f}")

    if small_run:
        # Use only first 1000 hours for fast testing
        n = min(n, 1000)
        features = features[:n]
        labels   = labels[:n]
        unix_ts  = unix_ts[:n]

    # ── Split ────────────────────────────────────────────────────────────────
    splits = _chronological_split(n)
    print(f"[train_model_a] train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")

    # ── Scaler ────────────────────────────────────────────────────────────────
    print("[train_model_a] Fitting scaler...")
    scaler = fit_scaler(features[splits["train"]])
    joblib.dump(scaler, out_dir / "model_a_scaler.pkl")
    print(f"[train_model_a] Scaler saved.")

    f_train = apply_scaler(features[splits["train"]], scaler)
    f_val   = apply_scaler(features[splits["val"]],   scaler)
    f_test  = apply_scaler(features[splits["test"]],  scaler)
    l_train = labels[splits["train"]]
    l_val   = labels[splits["val"]]
    l_test  = labels[splits["test"]]

    # ── Build datasets ────────────────────────────────────────────────────────
    max_train_frac = 0.30 if small_run else MAX_TRAIN_TIME_FRAC
    train_ds = HourlyWindowDataset(f_train, l_train, max_train_time_frac=max_train_frac)
    val_ds   = HourlyWindowDataset(f_val,   l_val,   max_train_time_frac=MAX_TRAIN_TIME_FRAC)
    print(f"[train_model_a] train_ds={len(train_ds)} val_ds={len(val_ds)} samples")

    # ── Save feature columns ─────────────────────────────────────────────────
    with open(out_dir / "feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f)

    # ── Train ensemble members ────────────────────────────────────────────────
    # Delete all member files upfront so an interrupted force-retrain run can
    # be resumed cleanly (without --force-retrain) on the next invocation.
    if force_retrain:
        for _i in range(len(ENSEMBLE_PLAN)):
            for _suffix in ("", "_ckpt"):
                _p = out_dir / f"model_a_member_{_i}{_suffix}.pt"
                if _p.exists():
                    _p.unlink()
                    print(f"  [force-retrain] Deleted {_p.name}")

    n_epochs = 20 if small_run else max_epochs
    all_val_logits: list[torch.Tensor] = []
    all_val_labels: list[torch.Tensor] = []

    for i, plan in enumerate(ENSEMBLE_PLAN):
        arch = plan["arch"]
        seed = plan["seed"]
        print(f"\n[train_model_a] Member {i}: arch={arch} seed={seed}")

        torch.manual_seed(seed)
        model = build_model_a(arch=arch, input_dim=N_FEATURES, hidden_dim=HIDDEN_DIM,
                               dropout=DROPOUT, drop_path_rate=DROP_PATH_RATE)

        ckpt_path       = out_dir / f"model_a_member_{i}.pt"
        ckpt_path_epoch = out_dir / f"model_a_member_{i}_ckpt.pt"

        _needs_train = force_retrain or not ckpt_path.exists() or ckpt_path_epoch.exists()
        if not _needs_train:
            # Verify saved weights are compatible with the current architecture
            try:
                _tmp_state = torch.load(ckpt_path, map_location="cpu")
                if any(k.startswith("_orig_mod.") for k in _tmp_state):
                    _tmp_state = {k.removeprefix("_orig_mod."): v for k, v in _tmp_state.items()}
                model.load_state_dict(_tmp_state)
                del _tmp_state
                print(f"  Already trained -- skipping (delete {ckpt_path.name} or use --force-retrain to redo)")
            except RuntimeError:
                print(f"  [WARN] Saved checkpoint incompatible (architecture changed) -- deleting and retraining")
                ckpt_path.unlink()
                _needs_train = True

        if _needs_train:
            t0 = time.time()
            best_val = train_single_member(
                model=model,
                train_dataset=train_ds,
                val_dataset=val_ds,
                device=device,
                out_path=ckpt_path,
                ckpt_path_epoch=ckpt_path_epoch,
                seed=seed,
                max_epochs=n_epochs,
                batch_size=batch_size,
                force_retrain=force_retrain,
            )
            elapsed = time.time() - t0
            print(f"  Member {i} done: best_val={best_val:.4f} ({elapsed:.1f}s)")

        # Verify no NaN weights (lesson from 2026-03-23 NaN bias incident)
        state = torch.load(ckpt_path, map_location="cpu")
        # Strip _orig_mod. prefix left by torch.compile()
        if any(k.startswith("_orig_mod.") for k in state):
            state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        for k, v in state.items():
            if not torch.all(torch.isfinite(v)):
                print(f"  [WARN] Member {i}: NaN/inf in {k} — zeroing")
                state[k] = torch.where(torch.isfinite(v), v, torch.zeros_like(v))
        torch.save(state, ckpt_path)

        # Collect val logits for Platt calibration
        model.load_state_dict(state)
        model.to(device).eval()
        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False,
                                num_workers=NUM_WORKERS,
                                persistent_workers=(NUM_WORKERS > 0),
                                prefetch_factor=(4 if NUM_WORKERS > 0 else None),
                                pin_memory=(device.type == "cuda"))
        with torch.no_grad():
            for batch in val_loader:
                x, y, _ = batch
                x = x.to(device, non_blocking=True)
                logit = model(x).squeeze(-1).float().cpu()
                all_val_logits.append(logit)
                if i == 0:
                    all_val_labels.append(y)

    # ── Platt calibration on averaged logits ─────────────────────────────────
    print("\n[train_model_a] Fitting Platt scaling on val set averaged logits...")
    n_val_samples = len(val_ds)
    # Re-collect all logits properly (stacked per member)
    member_logits: list[np.ndarray] = []
    val_labels_all: np.ndarray | None = None

    for i, plan in enumerate(ENSEMBLE_PLAN):
        arch = plan["arch"]
        seed = plan["seed"]
        model = build_model_a(arch=arch, input_dim=N_FEATURES, hidden_dim=HIDDEN_DIM,
                               dropout=DROPOUT, drop_path_rate=DROP_PATH_RATE)
        ckpt_path = out_dir / f"model_a_member_{i}.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.to(device).eval()

        val_loader = DataLoader(val_ds, batch_size=512, shuffle=False,
                                num_workers=NUM_WORKERS,
                                persistent_workers=(NUM_WORKERS > 0),
                                prefetch_factor=(4 if NUM_WORKERS > 0 else None),
                                pin_memory=(device.type == "cuda"))
        logits_list, labels_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                x, y, _ = batch
                x = x.to(device, non_blocking=True)
                logit = model(x).squeeze(-1).float().cpu().numpy()
                logits_list.append(logit)
                labels_list.append(y.numpy())

        member_logits.append(np.concatenate(logits_list))
        if val_labels_all is None:
            val_labels_all = np.concatenate(labels_list)

    avg_logits = np.mean(np.stack(member_logits, axis=0), axis=0)
    platt_params = fit_platt_scaling(
        torch.as_tensor(avg_logits, dtype=torch.float32),
        torch.as_tensor(val_labels_all, dtype=torch.float32),
    )
    with open(out_dir / "model_a_platt.json", "w") as f:
        json.dump(platt_params, f, indent=2)
    print(f"[train_model_a] Platt: a={platt_params['a']:.4f} b={platt_params['b']:.4f}")

    # ── Polymarket-aligned evaluation (go/no-go gate) ────────────────────────
    print("\n[train_model_a] Evaluating Polymarket profitability by timestep...")
    report = {"val": {}, "test": {}}

    eval_models: list[nn.Module] = []
    for i, plan in enumerate(ENSEMBLE_PLAN):
        _m = build_model_a(arch=plan["arch"], input_dim=N_FEATURES,
                            hidden_dim=HIDDEN_DIM, dropout=DROPOUT,
                            drop_path_rate=DROP_PATH_RATE)
        _state = torch.load(out_dir / f"model_a_member_{i}.pt", map_location="cpu")
        _m.load_state_dict(_state)
        _m.to(device).eval()
        eval_models.append(_m)

    platt_a = max(1.0, float(platt_params["a"]))
    platt_b = float(platt_params["b"])

    for split_name, f_split, l_split in [("val", f_val, l_val), ("test", f_test, l_test)]:
        for frac in [0.10, 0.25, 0.50, 0.75]:
            step = min(int(frac * N_STEPS), N_STEPS - 1)

            wins = []
            for h in range(len(f_split)):
                win = f_split[h, max(0, step - SEQ_LEN): step]
                if win.shape[0] < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - win.shape[0], win.shape[1]), dtype=np.float32)
                    win = np.concatenate([pad, win], axis=0)
                wins.append(win)
            x_batch = torch.as_tensor(np.stack(wins), dtype=torch.float32).to(device, non_blocking=True)
            x_batch = x_batch.nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

            member_lgts = []
            with torch.no_grad():
                for _m in eval_models:
                    lgt = _m(x_batch).squeeze(-1).float().cpu().numpy()
                    member_lgts.append(lgt)
            avg_lgts = np.mean(np.stack(member_lgts, axis=0), axis=0)
            probs_arr = torch.sigmoid(torch.tensor(avg_lgts / platt_a + platt_b)).numpy()
            trues_arr = l_split > 0.5
            preds_arr = probs_arr > 0.5

            bal_acc  = _balanced_accuracy(preds_arr, trues_arr)
            ev, n_trades, trade_rate = _simulate_poly_ev(probs_arr, trues_arr)
            recall_yes = float(preds_arr[trues_arr].mean())   if trues_arr.sum()  > 0 else 0.0
            recall_no  = float((~preds_arr[~trues_arr]).mean()) if (~trues_arr).sum() > 0 else 0.0

            frac_key = f"at_{int(frac*100)}pct"
            report[split_name][frac_key] = {
                "bal_acc":    round(bal_acc,    4),
                "ev":         round(ev,         5),
                "n_trades":   n_trades,
                "trade_rate": round(trade_rate, 3),
                "recall_yes": round(recall_yes, 4),
                "recall_no":  round(recall_no,  4),
            }
            ev_flag = "✓" if (n_trades >= 30 and ev > 0) else "✗"
            print(f"  [{split_name}] {frac_key}: bal_acc={bal_acc:.4f}  "
                  f"recall(YES={recall_yes:.3f} NO={recall_no:.3f})  "
                  f"poly_ev={ev:+.4f} {ev_flag} ({n_trades} trades, {trade_rate:.1%} rate)")

        r25 = report[split_name].get("at_25pct", {})
        bal_25 = r25.get("bal_acc", 0.0)
        ev_25  = r25.get("ev",      0.0)
        nt_25  = r25.get("n_trades", 0)
        gate_ok = bal_25 >= 0.51 and (nt_25 < 30 or ev_25 > 0)
        gate_str = "PASS" if gate_ok else "FAIL"
        print(f"  [{split_name}] go/no-go gate (bal_acc>=51% + ev>0): "
              f"{gate_str}  (bal_acc={bal_25:.4f}, ev={ev_25:+.4f})")

    for _m in eval_models:
        del _m
    torch.cuda.empty_cache()

    report_path = out_dir / "accuracy_by_timestep.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[train_model_a] Report saved to {report_path}")
    print("[train_model_a] Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Model A ensemble")
    parser.add_argument("--parquet", default=None,
                        help="Path to binance_1h_features.parquet")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory for models and artifacts")
    parser.add_argument("--small-run", action="store_true",
                        help="Quick test on 1000 hours, 20 epochs")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Delete all member files and retrain from scratch")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    config   = load_config()
    parquet  = Path(args.parquet) if args.parquet else config.artifacts_root / "hourly" / "binance_1h_features.parquet"
    out_dir  = Path(args.out_dir) if args.out_dir else config.artifacts_root / "hourly"

    if not parquet.exists():
        print(f"[train_model_a] Parquet not found: {parquet}")
        print("Run: python -m NN_Poly_bot.hourly.preprocess_1h first.")
        raise SystemExit(1)

    train_model_a_ensemble(
        parquet_path=parquet,
        out_dir=out_dir,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        small_run=args.small_run,
        force_retrain=args.force_retrain,
    )
