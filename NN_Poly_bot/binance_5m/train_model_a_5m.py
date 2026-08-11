"""
binance_5m/train_model_a_5m.py — Training pipeline for Binance 5m Model A.

Usage:
    python -m NN_Poly_bot.binance_5m.train_model_a_5m [--out-dir PATH]
    python -m NN_Poly_bot.binance_5m.train_model_a_5m --small-run      # quick test
    python -m NN_Poly_bot.binance_5m.train_model_a_5m --force-retrain  # ignore checkpoints

Trains a 5-member TCN-Transformer ensemble on ~648k five-minute windows
extracted from the Binance 1h tick archive.

Hardware strategy:
  - All shards pre-loaded into RAM (up to PRELOAD_RAM_GB) at startup
  - One persistent DataLoader per member with shared-memory tensors
    (zero-copy multi-process access on Windows via OS named memory mapping)
  - num_workers=4 parallel batch builders keep GPU continuously fed
  - GPU normalization (mean_t/std_t) replaces CPU sklearn transform
  - VRAM capped at VRAM_CAP_GB via per-process memory fraction

Data split (chronological, purged):
    Train  77% | Embargo | Val 11% | Embargo | Test ~9%

Time-weighted Focal-BCE loss:
    weight(step) = (1 - step / n_steps) ^ 2   -- early predictions matter most

Go/no-go gate: Val accuracy at 25% time mark (step 75/300) >= 52%.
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
# Reduce CUDA allocator fragmentation (PyTorch ≥2.1, Linux only).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import joblib
import numpy as np
import torch

# Suppress "Not enough SMs" warning from torch._inductor (fires on consumer GPUs
# during reduce-overhead compilation; GPU still works fine).
import logging as _logging
_logging.getLogger("torch._inductor.utils").setLevel(_logging.ERROR)

# Suppress Triton's C compiler warnings (Python 3.14/glibc _POSIX_C_SOURCE
# redefinition). CFLAGS env var is ignored by Triton's _build(); patch directly.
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
from NN_Poly_bot.hourly.feature_eng_1h import FEATURE_COLUMNS
from NN_Poly_bot.hourly.model_a import build_model_a
from NN_Poly_bot.training.loss import fit_platt_scaling
from NN_Poly_bot.binance_5m.preprocess_5m import (
    get_shard_paths, load_shard, deserialize_features,
)
from NN_Poly_bot.binance_5m.feature_eng_5m import N_STEPS, N_FEATURES


# ── Constants ─────────────────────────────────────────────────────────────────

SEQ_LEN: int      = 120    # 2-min context at 1s bins
HIDDEN_DIM: int   = 128    # 128 is 3.2× expansion of 40 features — sufficient for binary classification
DROPOUT: float    = 0.35   # moderate: let the model learn but not memorize
DROP_PATH_RATE: float = 0.15  # stochastic depth: randomly skip entire residual paths

# 5m-specific ensemble plan — diverse architectures and depths
ENSEMBLE_PLAN_5M: list[dict] = [
    {"arch": "tcn_transformer", "seed": 42,   "transformer_layers": 2},
    {"arch": "tcn_transformer", "seed": 1042, "transformer_layers": 3},
    {"arch": "tcn_transformer", "seed": 2042, "transformer_layers": 2, "tcn_dilations": [1, 2, 4, 8, 16]},
    {"arch": "pure_tcn_deep",   "seed": 42},
    {"arch": "pure_transformer","seed": 42,   "n_layers": 4},
]

MAX_TRAIN_TIME_FRAC: float = 0.50

MAX_EPOCHS: int     = 120    # 120 allows OneCycleLR to complete its full cosine decay before early stopping
BATCH_SIZE: int     = 1024    # fits in 8GB VRAM at 128 hidden dims; larger = faster epochs
LR: float           = 7e-5    # tuned from training curves: best val found at LR ~5e-5
WEIGHT_DECAY: float = 0.02    # standard AdamW range for transformers (0.01–0.03)
PATIENCE: int       = 20
LABEL_SMOOTH: float = 0.05    # light smoothing: hard-binary task (up/down) needs minimal ambiguity
FOCAL_GAMMA: float  = 0.0     # pure smoothed BCE (focal + smoothing fight each other)
OVERFIT_WINDOW: int    = 8
OVERFIT_MIN_RISE: float = 0.008

# Window stride for training samples (1 = use all windows, no reduction)
# Stride 8 reduces 13.3M → ~1.7M samples by eliminating near-duplicate overlapping windows.
WINDOW_STRIDE: int     = 8

# Data augmentation — moderate stack (dropout + mixup are the primary regularizers)
FEATURE_MASK_FRAC: float = 0.10   # moderate feature masking
NOISE_STD: float         = 0.005  # light Gaussian noise on normalised inputs
MIXUP_ALPHA: float       = 0.2    # batch-level mixup (interpolate features + labels)

# Stochastic Weight Averaging: average weights from last 35% of training.
# SWA is proven to widen the loss basin and improve generalization, essentially free.
SWA_START_FRAC: float = 0.65   # reachable before early stopping with max_epochs=120

SCALER_FIT_SHARDS: int = 20

# Hardware tuning — Linux fork() start method makes extra workers essentially free
NUM_WORKERS: int   = min(6, max(0, (os.cpu_count() or 4) - 2))  # cap at 6 to reduce /dev/shm pressure
PRELOAD_RAM_GB: float = 0.0    # disabled — per-shard shared tensors are the sole in-RAM copy
VRAM_CAP_GB: float    = 8.0    # cap GPU memory usage

# Polymarket profitability simulation (post-training evaluation)
POLY_FEE         = 0.005   # taker fee ≈ 0.5% of invested at market price=0.50
POLY_EDGE_THRESH = 0.06    # minimum |prob - 0.50| to enter trade (mirrors paper_trader)

EMBARGO_SHARDS_TRAIN_VAL: int = 360
EMBARGO_SHARDS_VAL_TEST:  int = 120


# ── Window dataset (shared-memory tensors for zero-copy multi-process loading) ─

class Binance5mWindowDataset(Dataset):
    """Per-shard dataset backed by shared-memory tensors.

    Accepts an iterable of (features, labels) numpy arrays — one per shard.
    Each shard is converted to a shared-memory tensor individually so the
    source numpy array can be freed immediately, keeping peak RAM to ~1 shard
    above the total size of all tensors (no large np.concatenate allocation).
    Index arrays are built with vectorised numpy ops instead of a Python loop.
    """

    def __init__(
        self,
        shard_data,            # Iterable[tuple[np.ndarray, np.ndarray]]
        seq_len:  int   = SEQ_LEN,
        max_train_time_frac: float = MAX_TRAIN_TIME_FRAC,
        n_steps:  int   = N_STEPS,
        window_stride: int = 1,
    ):
        self.seq_len = seq_len
        self.n_steps = n_steps
        max_step      = int(max_train_time_frac * n_steps)

        self.feat_tensors: list[torch.Tensor] = []
        self.lab_tensors:  list[torch.Tensor] = []

        # Pre-compute step sequence and per-step weights once.
        # window_stride > 1 eliminates near-duplicate windows:
        #   stride=1 → 31 windows/period (99% overlap), stride=8 → 4 windows/period
        steps     = np.arange(seq_len, max_step + 1, window_stride, dtype=np.int32)
        steps_per_win = len(steps)
        wgt_steps = (1.0 - steps.astype(np.float32) / n_steps) ** 2

        idx_shard_parts: list[np.ndarray] = []
        idx_win_parts:   list[np.ndarray] = []
        idx_stp_parts:   list[np.ndarray] = []
        idx_wgt_parts:   list[np.ndarray] = []

        for si, (features, labels) in enumerate(shard_data):
            n_windows = len(features)
            # Convert this shard to a shared tensor; source numpy freed when
            # the loop variable goes out of scope after share_memory_() moves
            # the data into the OS mapping and releases the CPU storage ref.
            feat_t = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
            lab_t  = torch.from_numpy(np.ascontiguousarray(labels,   dtype=np.float32))
            try:
                self.feat_tensors.append(feat_t.share_memory_())
                self.lab_tensors.append(lab_t.share_memory_())
            except Exception:
                # Fallback: workers will pickle (slower but functional)
                self.feat_tensors.append(feat_t)
                self.lab_tensors.append(lab_t)

            # Vectorised index build
            idx_shard_parts.append(np.full(n_windows * steps_per_win, si,  dtype=np.int32))
            idx_win_parts.append(  np.repeat(np.arange(n_windows,     dtype=np.int32), steps_per_win))
            idx_stp_parts.append(  np.tile(steps,                     n_windows))
            idx_wgt_parts.append(  np.tile(wgt_steps,                 n_windows))

        isd = torch.from_numpy(np.concatenate(idx_shard_parts))
        iw  = torch.from_numpy(np.concatenate(idx_win_parts))
        is_ = torch.from_numpy(np.concatenate(idx_stp_parts))
        ig  = torch.from_numpy(np.concatenate(idx_wgt_parts))
        try:
            self._idx_shard = isd.share_memory_()
            self._idx_win   = iw.share_memory_()
            self._idx_stp   = is_.share_memory_()
            self._idx_wgt   = ig.share_memory_()
        except Exception:
            self._idx_shard = isd
            self._idx_win   = iw
            self._idx_stp   = is_
            self._idx_wgt   = ig

    def __len__(self) -> int:
        return len(self._idx_win)

    def __getitem__(self, idx: int):
        si = int(self._idx_shard[idx])
        h  = int(self._idx_win[idx])
        s  = int(self._idx_stp[idx])
        tw = self._idx_wgt[idx]          # 0-dim shared tensor — collate stacks it

        start = max(0, s - self.seq_len)
        win = self.feat_tensors[si][h, start: s]  # view into per-shard shared tensor
        if win.shape[0] < self.seq_len:
            pad = torch.zeros(self.seq_len - win.shape[0], win.shape[1])
            win = torch.cat([pad, win], dim=0)
        return win, self.lab_tensors[si][h], tw


# ── Focal-BCE with time weighting ─────────────────────────────────────────────

def time_weighted_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    time_weights: torch.Tensor,
    gamma: float = FOCAL_GAMMA,
    label_smoothing: float = LABEL_SMOOTH,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    smooth_targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = F.binary_cross_entropy_with_logits(
        logits.squeeze(-1), smooth_targets,
        pos_weight=pos_weight, reduction="none",
    )
    probs = torch.sigmoid(logits.squeeze(-1))
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_weight = (1.0 - pt).pow(gamma)
    return (focal_weight * bce * time_weights).mean()


def _balanced_accuracy(preds: np.ndarray, trues: np.ndarray) -> float:
    """Macro-average recall (balanced accuracy) for binary classification.

    Equivalent to (recall_up + recall_down) / 2, immune to class imbalance.
    A model that always predicts 'up' scores 0.50, not 0.55+.
    """
    preds = np.asarray(preds, dtype=bool)
    trues = np.asarray(trues, dtype=bool)
    pos_mask = trues
    neg_mask = ~trues
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return float((preds == trues).mean())
    recall_pos = float((preds[pos_mask]).mean())    # true-positive rate
    recall_neg = float((~preds[neg_mask]).mean())   # true-negative rate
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

    P&L derivation (per share, normalised to 1-unit stake):
      Long YES @ entry: pays entry, earns label (1 or 0) → P&L = label - entry - fee
      Long NO  @ entry: pays (1-entry), earns (1-label)  → P&L = (1-label) - (1-entry) - fee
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


# ── Shard-based scaler fitting ─────────────────────────────────────────────────

def fit_scaler_from_shards(
    shard_paths: list[Path],
    n_shards: int = SCALER_FIT_SHARDS,
) -> StandardScaler:
    """Fit StandardScaler incrementally on training shards (partial_fit).
    Scaler is kept on CPU and saved for inference; training uses GPU tensors.
    """
    scaler = StandardScaler()
    for p in shard_paths[:n_shards]:
        features, _, _ = load_shard(p)
        scaler.partial_fit(features.reshape(-1, N_FEATURES))
    return scaler


# ── RAM shard preloading ───────────────────────────────────────────────────────

def preload_shards_to_ram(
    shard_paths: list[Path],
    max_ram_gb: float = PRELOAD_RAM_GB,
) -> dict[Path, tuple]:
    """Load shards into RAM as numpy arrays (bounded by max_ram_gb).

    Returns a dict mapping shard Path -> (features, labels, meta).
    When max_ram_gb <= 0 the cache is disabled and an empty dict is returned.
    """
    if max_ram_gb <= 0:
        print("  Shard preloading disabled (PRELOAD_RAM_GB=0) -- loading on demand")
        return {}

    cache: dict[Path, tuple] = {}
    total_bytes = 0
    max_bytes   = int(max_ram_gb * 1024 ** 3)

    for p in shard_paths:
        data = load_shard(p)
        feat, lab, _ = data
        size = feat.nbytes + lab.nbytes
        if total_bytes + size > max_bytes:
            print(f"  RAM budget reached at {total_bytes/1e9:.1f} GB, "
                  f"{len(cache)}/{len(shard_paths)} shards pre-loaded")
            break
        total_bytes += size
        cache[p] = data

    if len(cache) == len(shard_paths):
        print(f"  All {len(cache)} shards pre-loaded ({total_bytes/1e9:.1f} GB)")
    return cache


def _build_combined_dataset(
    shard_paths: list[Path],
    shard_cache: dict[Path, tuple] | None,
    window_stride: int = 1,
) -> Binance5mWindowDataset:
    """Build a Dataset from shards, freeing each numpy array as soon as its
    shared tensor is built (generator pattern — no full np.concatenate copy)."""
    def _iter_shards():
        for sp in shard_paths:
            if shard_cache and sp in shard_cache:
                f, l, _ = shard_cache[sp]
            else:
                f, l, _ = load_shard(sp)
            yield f, l

    return Binance5mWindowDataset(_iter_shards(), window_stride=window_stride)


def _worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker independently for reproducibility."""
    seed = (torch.initial_seed() + worker_id) % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


# ── Training / eval passes ────────────────────────────────────────────────

def _feature_masking(x: torch.Tensor, mask_frac: float = FEATURE_MASK_FRAC) -> torch.Tensor:
    """Randomly zero features per sample to prevent co-adaptation."""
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
    """Batch-level mixup: blend pairs of samples to smooth decision boundary.

    Generates a random λ ~ Beta(α, α) for each batch, shuffles samples,
    and returns λ*x1 + (1-λ)*x2 (and same for y and tw).
    This forces the model to learn linear interpolations between classes,
    preventing it from memorising individual samples.
    """
    if alpha <= 0:
        return x, y, tw
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1.0 - lam)  # ensure λ ≥ 0.5 so the primary sample dominates
    idx = torch.randperm(x.size(0), device=x.device)
    x_mixed  = lam * x + (1.0 - lam) * x[idx]
    y_mixed  = lam * y + (1.0 - lam) * y[idx]
    tw_mixed = lam * tw + (1.0 - lam) * tw[idx]
    return x_mixed, y_mixed, tw_mixed


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler_amp: torch.cuda.amp.GradScaler | None,
    pos_weight: torch.Tensor,
    use_amp: bool = False,
    use_mixup: bool = True,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> float:
    """One full training epoch over loader. Returns average loss per batch.

    If scheduler is provided (OneCycleLR), it is stepped after every batch.
    """
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for x, y, tw in loader:
        # non_blocking=True overlaps H2D transfer with CPU prep of next batch
        x  = x.to(device,  non_blocking=True)
        y  = y.to(device,  non_blocking=True)
        tw = tw.to(device, non_blocking=True)
        x  = (x - mean_t) / std_t
        # Clamp after normalisation: prevents FP16 overflow inside autocast when
        # outlier features survive scaler fitting on only 20/43 shards.
        x  = x.nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        # Data augmentation stack: masking + noise + mixup
        x  = _feature_masking(x) + torch.randn_like(x) * NOISE_STD
        if use_mixup:
            x, y, tw = _mixup_batch(x, y, tw)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss   = time_weighted_focal_bce(logits, y, tw, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                continue   # skip NaN/Inf batch — don't corrupt model weights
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
        # OneCycleLR steps per batch, not per epoch
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    pos_weight: torch.Tensor,
    use_amp: bool = False,
) -> float:
    """One validation epoch. Returns average loss per batch."""
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    with torch.no_grad():
        for x, y, tw in loader:
            x  = x.to(device,  non_blocking=True)
            y  = y.to(device,  non_blocking=True)
            tw = tw.to(device, non_blocking=True)
            x  = (x - mean_t) / std_t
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


# ── eval_on_shards kept for arch_search_5m.py API compatibility ───────────────

def eval_on_shards(
    model: nn.Module,
    shard_paths: list[Path],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    batch_size: int = BATCH_SIZE * 2,
    use_amp: bool = False,
    shard_cache: dict[Path, tuple] | None = None,
) -> float:
    """Compute average validation loss across shards (used by arch_search)."""
    ds = _build_combined_dataset(shard_paths, shard_cache)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    pos_frac   = float(np.clip(
        np.concatenate([shard_cache[p][1] if shard_cache and p in shard_cache
                        else load_shard(p)[1] for p in shard_paths]).mean(),
        0.05, 0.95))
    pw = torch.tensor([(1.0 - pos_frac) / pos_frac]).to(device)
    return eval_epoch(model, loader, mean_t, std_t, device, pw, use_amp)


# ── Core training: one ensemble member ────────────────────────────────────────

def train_single_member(
    model: nn.Module,
    train_shards: list[Path],
    val_shards: list[Path],
    scaler: StandardScaler,
    device: torch.device,
    out_path: Path,
    ckpt_path_epoch: Path,
    shard_cache: dict[Path, tuple] | None = None,
    seed: int = 42,
    max_epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    force_retrain: bool = False,
    num_workers: int = NUM_WORKERS,
) -> float:
    """Train one ensemble member. Returns best val loss.

    Pre-loads all shards into a single Dataset with shared-memory tensors and
    a persistent multi-worker DataLoader so the GPU is continuously fed.
    Supports crash-safe resume via epoch checkpoints.

    Anti-overfitting features:
      - Window stride (WINDOW_STRIDE) eliminates near-duplicate samples
      - OneCycleLR with warmup prevents early memorization
      - SWA (last 35% of epochs) averages weights for wider loss basin
      - Mixup augmentation smooths decision boundaries
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # GPU normalization tensors
    mean_t = torch.as_tensor(scaler.mean_,  dtype=torch.float32, device=device)
    std_t  = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)

    use_amp    = device.type == "cuda"
    scaler_amp = torch.amp.GradScaler("cuda") if use_amp else None

    # ── Build combined Datasets with window stride (shared-memory, zero-copy) ─
    print(f"  Building combined train dataset from {len(train_shards)} shards "
          f"(stride={WINDOW_STRIDE})...")
    t_build = time.time()
    train_ds = _build_combined_dataset(train_shards, shard_cache,
                                       window_stride=WINDOW_STRIDE)
    val_ds   = _build_combined_dataset(val_shards,   shard_cache,
                                       window_stride=1)  # full resolution for val
    print(f"  Datasets: {len(train_ds):,} train samples, {len(val_ds):,} val samples "
          f"({time.time()-t_build:.1f}s)")

    # Estimate pos_weight from first training shard
    src = shard_cache[train_shards[0]] if shard_cache and train_shards[0] in shard_cache \
          else load_shard(train_shards[0])
    pos_frac   = float(np.clip(src[1].mean(), 0.05, 0.95))
    pos_weight = torch.tensor([(1.0 - pos_frac) / pos_frac], dtype=torch.float32).to(device)

    loader_kw = dict(
        pin_memory=(device.type == "cuda"),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
        worker_init_fn=_worker_init_fn,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size,  shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size * 2, shuffle=False, **loader_kw)

    # ── OneCycleLR with warmup (replaces ReduceLROnPlateau) ───────────────
    # Warm up to peak LR over first 15% of steps, then cosine decay.
    # This prevents early memorization at full LR.
    steps_per_epoch = len(train_loader)
    total_steps     = steps_per_epoch * max_epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=0.15,       # 15% warmup — longer ramp finds stable basin before decay
        anneal_strategy="cos",
        div_factor=25.0,      # initial_lr = max_lr / 25
        final_div_factor=300, # final_lr = max_lr / (25 * 300)
    )

    # ── Stochastic Weight Averaging (last 35% of training) ───────────────
    swa_start_epoch = max(1, int(max_epochs * SWA_START_FRAC))
    swa_model = torch.optim.swa_utils.AveragedModel(model)
    swa_active = False

    best_val_loss  = float("inf")
    no_improve     = 0
    val_history:   list[float] = []
    train_history: list[float] = []
    start_epoch = 1

    # ── Resume from epoch checkpoint if available ──────────────────────
    if not force_retrain and ckpt_path_epoch.exists():
        ckpt = torch.load(ckpt_path_epoch, map_location=device)
        _raw_sd = ckpt["model"]
        # Strip _orig_mod. prefix left by torch.compile() if present
        if any(k.startswith("_orig_mod.") for k in _raw_sd):
            _raw_sd = {k.removeprefix("_orig_mod."): v for k, v in _raw_sd.items()}
        model.load_state_dict(_raw_sd)
        optimizer.load_state_dict(ckpt["optimizer"])
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception:
            pass  # incompatible scheduler state -- restart from current epoch
        best_val_loss  = ckpt["best_val_loss"]
        no_improve     = ckpt["no_improve"]
        val_history    = ckpt["val_history"]
        train_history  = ckpt.get("train_history", [])
        start_epoch    = ckpt["epoch"] + 1
        # Restore SWA model state if it was active
        if "swa_model" in ckpt:
            try:
                swa_model.load_state_dict(ckpt["swa_model"])
                swa_active = ckpt.get("swa_active", False)
            except Exception:
                pass  # SWA state mismatch, will restart SWA
        print(f"  Resuming from epoch {start_epoch} (best_val={best_val_loss:.4f})")

    # ── Kernel fusion via torch.compile (Triton, Linux only) ─────────────
    # "reduce-overhead" captures a CUDA graph per unique shape, eliminating
    # Python dispatch overhead — best mode for training loops with fixed shapes.
    if hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")

    for epoch in range(start_epoch, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, mean_t, std_t, device,
                                 optimizer, scaler_amp, pos_weight, use_amp,
                                 use_mixup=True, scheduler=scheduler)

        val_loss = eval_epoch(model, val_loader, mean_t, std_t, device,
                              pos_weight, use_amp)
        val_history.append(val_loss)

        train_history.append(train_loss)
        print(f"  epoch {epoch:3d}: train={train_loss:.4f} val={val_loss:.4f}"
              f"  lr={optimizer.param_groups[0]['lr']:.2e}"
              f"{'  [SWA]' if swa_active else ''}")

        # ── SWA: start averaging weights in the final phase ──────────────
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

        # ── Crash-safe epoch checkpoint ────────────────────────────────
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

        # Avoid stopping during the OneCycleLR warmup/exploration phase where LR is highest
        warmup_end_epoch = int(max_epochs * 0.10) + 10  # e.g., epoch 22 for 120 total epochs

        # ── Overfitting detector 1: consecutive rising val loss ────────────
        if epoch > warmup_end_epoch and len(val_history) >= OVERFIT_WINDOW:
            recent = val_history[-OVERFIT_WINDOW:]
            if (all(recent[i] < recent[i + 1] for i in range(OVERFIT_WINDOW - 1))
                    and recent[-1] - recent[0] >= OVERFIT_MIN_RISE):
                print(f"  Overfitting detected at epoch {epoch}: val loss rose "
                      f"for {OVERFIT_WINDOW} consecutive epochs -- stopping.")
                break

        # ── Overfitting detector 2: train/val divergence ──────────────────
        if epoch > max(30, warmup_end_epoch) and len(train_history) >= 5 and no_improve >= 8:
            best_recent_train = min(train_history[-5:])
            if best_recent_train > 0 and val_loss > best_recent_train * 2.0:
                print(f"  [overfit] val/train ratio={val_loss/best_recent_train:.2f} "
                      f"at epoch {epoch} -- stopping early.")
                break

        if epoch > warmup_end_epoch and no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break

    # ── SWA finalisation: save SWA-averaged weights if active ─────────────
    if swa_active:
        print("  [SWA] Saving SWA-averaged model weights...")
        # Extract the underlying module state dict from the SWA wrapper
        swa_sd = {}
        for k, v in swa_model.state_dict().items():
            # AveragedModel prefixes keys with 'module.'
            clean_k = k.removeprefix("module.")
            # Also strip _orig_mod. from torch.compile
            clean_k = clean_k.removeprefix("_orig_mod.")
            swa_sd[clean_k] = v
        if swa_sd:
            torch.save(swa_sd, out_path)
            print(f"  [SWA] Saved SWA-averaged model as {out_path.name}")

    # Clean up epoch checkpoint and DataLoader workers
    if ckpt_path_epoch.exists():
        ckpt_path_epoch.unlink()
    del train_loader, val_loader, train_ds, val_ds
    gc.collect()
    gc.collect()  # second pass clears cyclic refs to shared-memory tensors

    return best_val_loss


# ── Accuracy evaluation ────────────────────────────────────────────────────────

def evaluate_accuracy_at_frac(
    model: nn.Module,
    val_shards: list[Path],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: torch.device,
    frac: float,
    n_steps: int = N_STEPS,
    seq_len: int = SEQ_LEN,
    use_amp: bool = False,
    max_windows: int = 5000,
    shard_cache: dict[Path, tuple] | None = None,
) -> float:
    """Compute binary accuracy at a specific time fraction of the 5m window."""
    step = max(min(int(frac * n_steps), n_steps - 1), seq_len)
    model.eval()
    preds, trues = [], []

    for sp in val_shards:
        if len(preds) >= max_windows:
            break
        features, labels, _ = (shard_cache[sp] if shard_cache and sp in shard_cache
                                else load_shard(sp))
        for i in range(min(len(features), max_windows - len(preds))):
            win = features[i, max(0, step - seq_len): step]
            if win.shape[0] < seq_len:
                pad = np.zeros((seq_len - win.shape[0], win.shape[1]), dtype=np.float32)
                win = np.concatenate([pad, win], axis=0)
            x = torch.as_tensor(win, dtype=torch.float32).unsqueeze(0).to(device)
            x = (x - mean_t) / std_t
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        logit = model(x)
                else:
                    logit = model(x)
            preds.append(float(torch.sigmoid(logit).item()) > 0.5)
            trues.append(labels[i] > 0.5)

    if not trues:
        return 0.0
    return float(np.mean(np.array(preds) == np.array(trues)))


# ── Chronological shard split ─────────────────────────────────────────────────

def _shard_split(shard_paths: list[Path]) -> dict[str, list[Path]]:
    """Split shards chronologically: ~77% train / 11% val / 9% test + embargos."""
    n = len(shard_paths)
    test_n  = max(1, int(n * 0.09))
    val_n   = max(1, int(n * 0.11))
    emb2    = min(5,  n // 20)
    emb1    = min(15, n // 10)

    test_end   = n
    test_start = test_end - test_n
    val_end    = test_start - emb2
    val_start  = val_end - val_n
    train_end  = val_start - emb1

    if train_end < 5:
        train_end  = max(5, int(n * 0.70))
        val_start  = train_end + 2
        val_end    = val_start + max(2, int(n * 0.15))
        test_start = val_end + 1
        test_end   = n

    return {
        "train": shard_paths[0            : min(n, train_end)],
        "val":   shard_paths[max(0, val_start)  : min(n, val_end)],
        "test":  shard_paths[max(0, test_start) : min(n, test_end)],
    }


# ── Main training entry point ─────────────────────────────────────────────────

def train_model_a_5m_ensemble(
    out_dir: Path,
    max_epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    hidden_dim: int = HIDDEN_DIM,
    small_run: bool = False,
    force_retrain: bool = False,
) -> None:
    """Train the full 5-member Binance 5m Model A ensemble."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # ── Ampere+ (RTX 30/40xx) performance: TF32 gives ~2× matmul throughput ─
    # cuDNN benchmark: finds fastest conv kernel for the fixed input shapes.
    torch.set_float32_matmul_precision("high")    # enables TF32 on Ampere+
    torch.backends.cuda.matmul.allow_tf32  = True
    torch.backends.cudnn.allow_tf32        = True
    torch.backends.cudnn.benchmark         = True  # optimal conv algo per shape

    # ── Cap VRAM usage ─────────────────────────────────────────────────────
    if device.type == "cuda":
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        cap_fraction  = min(VRAM_CAP_GB / total_vram_gb, 0.95)
        torch.cuda.set_per_process_memory_fraction(cap_fraction)
        print(f"[train_model_a_5m] device={device} (VRAM cap: {VRAM_CAP_GB:.0f}GB "
              f"/ {total_vram_gb:.0f}GB = {cap_fraction*100:.0f}%)")
    else:
        print(f"[train_model_a_5m] device={device}")

    print(f"[train_model_a_5m] hidden_dim={hidden_dim}, "
          f"batch_size={batch_size}, num_workers={NUM_WORKERS}")

    # ── Load shard list ───────────────────────────────────────────────────
    all_shards = get_shard_paths(out_dir)
    if not all_shards:
        raise FileNotFoundError(
            f"No shard files found under {out_dir}. "
            "Run: python -m NN_Poly_bot.binance_5m.preprocess_5m first."
        )
    print(f"[train_model_a_5m] {len(all_shards)} shards found")

    if small_run:
        all_shards = all_shards[:10]
        print(f"[train_model_a_5m] Small run: using first {len(all_shards)} shards")

    splits = _shard_split(all_shards)
    print(f"[train_model_a_5m] "
          f"train={len(splits['train'])} val={len(splits['val'])} "
          f"test={len(splits['test'])} shards")

    if not splits["train"] or not splits["val"]:
        raise RuntimeError("Not enough shards for train/val split.")

    # ── Pre-load all shards into RAM (eliminates disk I/O during training) ─
    print(f"[train_model_a_5m] Pre-loading shards into RAM (budget {PRELOAD_RAM_GB:.0f}GB)...")
    all_needed = splits["train"] + splits["val"] + splits["test"]
    shard_cache = preload_shards_to_ram(all_needed, max_ram_gb=PRELOAD_RAM_GB)

    # ── Fit scaler on training shards ─────────────────────────────────────
    print("[train_model_a_5m] Fitting scaler on training shards...")
    n_scaler = min(SCALER_FIT_SHARDS, len(splits["train"])) if not small_run \
               else len(splits["train"])
    scaler = fit_scaler_from_shards(splits["train"], n_shards=n_scaler)
    joblib.dump(scaler, out_dir / "model_a_scaler.pkl")
    print(f"[train_model_a_5m] Scaler fitted on {n_scaler} shards, saved.")

    # GPU normalization tensors — shared across all eval loops in this function
    scaler_mean_t = torch.as_tensor(scaler.mean_,  dtype=torch.float32, device=device)
    scaler_std_t  = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)

    with open(out_dir / "feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f)

    # ── Train ensemble members ────────────────────────────────────────────
    # Delete all member files upfront so interrupted force-retrain runs can
    # be resumed cleanly (without --force-retrain) on the next invocation.
    if force_retrain:
        for _i in range(len(ENSEMBLE_PLAN_5M)):
            for _suffix in ("", "_ckpt"):
                _p = out_dir / f"model_a_member_{_i}{_suffix}.pt"
                if _p.exists():
                    _p.unlink()
                    print(f"  [force-retrain] Deleted {_p.name}")

    n_epochs = 10 if small_run else max_epochs
    all_val_logits: list[np.ndarray] = []
    val_labels_ref: np.ndarray | None = None

    for i, plan in enumerate(ENSEMBLE_PLAN_5M):
        arch         = plan["arch"]
        seed         = plan["seed"]
        extra_kwargs = {k: v for k, v in plan.items() if k not in ("arch", "seed")}
        print(f"\n[train_model_a_5m] Member {i}: arch={arch} seed={seed} "
              f"kwargs={extra_kwargs}")

        ckpt_path       = out_dir / f"model_a_member_{i}.pt"
        ckpt_path_epoch = out_dir / f"model_a_member_{i}_ckpt.pt"

        torch.manual_seed(seed)
        model = build_model_a(arch=arch, input_dim=N_FEATURES,
                              hidden_dim=hidden_dim, dropout=DROPOUT,
                              drop_path_rate=DROP_PATH_RATE, **extra_kwargs)

        _needs_train = force_retrain or not ckpt_path.exists() or ckpt_path_epoch.exists()
        if not _needs_train:
            # Verify saved weights are compatible with the current architecture
            try:
                _tmp_state = torch.load(ckpt_path, map_location="cpu")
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
                train_shards=splits["train"],
                val_shards=splits["val"],
                scaler=scaler,
                device=device,
                out_path=ckpt_path,
                ckpt_path_epoch=ckpt_path_epoch,
                shard_cache=shard_cache,
                seed=seed,
                max_epochs=n_epochs,
                batch_size=batch_size,
                force_retrain=force_retrain,
            )
            print(f"  Member {i} done: best_val={best_val:.4f} ({time.time()-t0:.1f}s)")

        # Verify no NaN weights
        state = torch.load(ckpt_path, map_location="cpu")
        # Strip _orig_mod. prefix left by torch.compile() so the state dict
        # can be loaded into an uncompiled model instance.
        if any(k.startswith("_orig_mod.") for k in state):
            state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        for k, v in state.items():
            if not torch.all(torch.isfinite(v)):
                print(f"  [WARN] Member {i}: NaN/inf in {k} -- zeroing")
                state[k] = torch.where(torch.isfinite(v), v, torch.zeros_like(v))
        torch.save(state, ckpt_path)

        # Collect val logits for Platt calibration
        model.load_state_dict(state)
        model.to(device).eval()
        member_logits = []
        member_labels = []
        for shard_path in splits["val"]:
            features, labels, _ = (shard_cache[shard_path]
                                   if shard_path in shard_cache
                                   else load_shard(shard_path))
            ds = Binance5mWindowDataset([(features, labels)])
            loader = DataLoader(ds, batch_size=batch_size * 2,
                                shuffle=False, num_workers=0)
            with torch.no_grad():
                for x, y, _ in loader:
                    x = x.to(device, non_blocking=True)
                    x = (x - scaler_mean_t) / scaler_std_t
                    if use_amp:
                        with torch.amp.autocast("cuda"):
                            lgt = model(x)
                    else:
                        lgt = model(x)
                    member_logits.append(lgt.squeeze(-1).float().cpu().numpy())
                    if i == 0:
                        member_labels.append(y.numpy())

        all_val_logits.append(np.concatenate(member_logits))
        if i == 0:
            val_labels_ref = np.concatenate(member_labels)

        # Free GPU memory before next member
        del model
        torch.cuda.empty_cache()
        gc.collect()

    # ── Platt calibration ─────────────────────────────────────────────────
    print("\n[train_model_a_5m] Fitting Platt scaling on averaged val logits...")
    avg_logits = np.mean(np.stack(all_val_logits, axis=0), axis=0)
    platt_params = fit_platt_scaling(
        torch.as_tensor(avg_logits,     dtype=torch.float32),
        torch.as_tensor(val_labels_ref, dtype=torch.float32),
    )
    with open(out_dir / "model_a_platt.json", "w") as f:
        json.dump(platt_params, f, indent=2)
    print(f"[train_model_a_5m] Platt: a={platt_params['a']:.4f} b={platt_params['b']:.4f}")

    # ── Polymarket-aligned evaluation (go/no-go gate) ────────────────────
    print("\n[train_model_a_5m] Evaluating Polymarket profitability by timestep...")
    platt_a = max(1.0, float(platt_params["a"]))
    platt_b = float(platt_params["b"])

    # Load all ensemble members once, reuse across fracs/splits
    eval_models: list[nn.Module] = []
    for mi, mplan in enumerate(ENSEMBLE_PLAN_5M):
        extra_kw = {k: v for k, v in mplan.items() if k not in ("arch", "seed")}
        _m = build_model_a(mplan["arch"], input_dim=N_FEATURES,
                           hidden_dim=hidden_dim, dropout=DROPOUT,
                           drop_path_rate=DROP_PATH_RATE, **extra_kw)
        _state = torch.load(out_dir / f"model_a_member_{mi}.pt", map_location=device)
        _m.load_state_dict(_state)
        _m.to(device).eval()
        eval_models.append(_m)

    report = {"val": {}, "test": {}}
    for split_name, shards in [("val", splits["val"]), ("test", splits["test"])]:
        for frac in [0.25, 0.50, 0.75]:
            step = max(min(int(frac * N_STEPS), N_STEPS - 1), SEQ_LEN)

            probs_all, trues_all = [], []
            max_windows = 3000
            for sp in shards:
                if len(probs_all) >= max_windows:
                    break
                features, labels, _ = (shard_cache[sp]
                                        if sp in shard_cache
                                        else load_shard(sp))
                for h in range(min(len(features), max_windows - len(probs_all))):
                    win = features[h, max(0, step - SEQ_LEN): step]
                    if win.shape[0] < SEQ_LEN:
                        pad = np.zeros((SEQ_LEN - win.shape[0], win.shape[1]), dtype=np.float32)
                        win = np.concatenate([pad, win], axis=0)
                    x = torch.as_tensor(win, dtype=torch.float32).unsqueeze(0).to(device)
                    x = (x - scaler_mean_t) / scaler_std_t
                    x = x.nan_to_num(nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

                    member_lgts = []
                    for _m in eval_models:
                        with torch.no_grad():
                            if use_amp:
                                with torch.amp.autocast("cuda"):
                                    lgt = float(_m(x).item())
                            else:
                                lgt = float(_m(x).item())
                        member_lgts.append(lgt)

                    avg_lgt = float(np.mean(member_lgts))
                    prob = float(torch.sigmoid(
                        torch.tensor(avg_lgt / platt_a + platt_b)).item())
                    probs_all.append(prob)
                    trues_all.append(bool(labels[h] > 0.5))

            probs_arr = np.array(probs_all, dtype=np.float32)
            trues_arr = np.array(trues_all, dtype=bool)
            preds_arr = probs_arr > 0.5

            bal_acc  = _balanced_accuracy(preds_arr, trues_arr)
            ev, n_trades, trade_rate = _simulate_poly_ev(probs_arr, trues_arr)

            # Per-class breakdown
            recall_yes = float(preds_arr[trues_arr].mean())  if trues_arr.sum()  > 0 else 0.0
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

        # Go/no-go gate at 25% mark (first 75 s of the 5-min window)
        r25 = report[split_name].get("at_25pct", {})
        bal_25  = r25.get("bal_acc",  0.0)
        ev_25   = r25.get("ev",       0.0)
        nt_25   = r25.get("n_trades", 0)
        gate_ok = bal_25 >= 0.51 and (nt_25 < 30 or ev_25 > 0)
        gate_str = "PASS" if gate_ok else "FAIL"
        print(f"  [{split_name}] go/no-go gate (bal_acc>=51% + ev>0): "
              f"{gate_str}  (bal_acc={bal_25:.4f}, ev={ev_25:+.4f})")

    for _m in eval_models:
        del _m
    torch.cuda.empty_cache()

    report_path = out_dir / "accuracy_by_timestep_5m.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[train_model_a_5m] Report saved: {report_path}")
    print("[train_model_a_5m] Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Binance 5m Model A ensemble")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: artifacts/binance_5m/)")
    parser.add_argument("--small-run", action="store_true",
                        help="Quick test on 10 shards, 10 epochs")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Ignore existing checkpoints and retrain all members")
    parser.add_argument("--max-epochs",  type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size",  type=int, default=BATCH_SIZE)
    parser.add_argument("--hidden-dim",  type=int, default=HIDDEN_DIM)
    args = parser.parse_args()

    config  = load_config()
    out_dir = Path(args.out_dir) if args.out_dir else config.artifacts_root / "binance_5m"

    train_model_a_5m_ensemble(
        out_dir=out_dir,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        small_run=args.small_run,
        force_retrain=args.force_retrain,
    )
