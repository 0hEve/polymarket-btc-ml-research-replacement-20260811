from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from NN_Poly_bot.config.env import Config
from NN_Poly_bot.features.feature_engineering import build_feature_matrix


@dataclass
class HistoricalDataset(Dataset):
    X: np.ndarray
    y: np.ndarray
    seq_len: int

    def __len__(self) -> int:
        """
        If X is 3D (N, seq_len, feat), we assume pre-built sequences and simply
        return the number of sequences. If X is 2D (N, feat), we fall back to
        constructing sliding windows over the flat feature matrix.
        """
        if self.X.ndim == 3:
            return int(self.X.shape[0])
        # Number of valid sliding windows of length seq_len over the flat X array.
        # For X of length N, there are (N - seq_len + 1) sequences.
        return max(0, self.X.shape[0] - self.seq_len + 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return a single (x_seq, y_label) pair.
        - If X is 3D, we assume it already contains [seq_len, feature_dim] windows
          and y is aligned one-to-one with those windows.
        - If X is 2D, we lazily slice a sliding window of length seq_len and align
          the label to the last timestep in the window.
        """
        if self.X.ndim == 3:
            x_seq = self.X[idx]
            y_label = self.y[idx]
        else:
            # Lazily slice a [seq_len, feature_dim] window and its corresponding label.
            start = idx
            end = idx + self.seq_len
            x_seq = self.X[start:end]
            # Label is aligned to the last timestep in the window
            y_label = self.y[end - 1]

        x_t = torch.as_tensor(x_seq, dtype=torch.float32)
        y_t = torch.as_tensor(y_label, dtype=torch.float32)
        return x_t, y_t


def _debug_log(location: str, message: str, data: dict, hypothesis_id: str, run_id: str) -> None:
    # region agent log
    payload = {
        "sessionId": "de8d9b",
        "id": f"log_{int(time.time() * 1000)}",
        "timestamp": int(time.time() * 1000),
        "location": location,
        "message": message,
        "data": data,
        "runId": run_id,
        "hypothesisId": hypothesis_id,
    }
    try:
        with open("debug-de8d9b.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except OSError:
        pass
    # endregion


def load_preprocessed_for_training(
    config: Config,
    label_column: str = "label",
    run_id: str = "pre-train",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a preprocessed parquet dataset (if present) and build (X, y).
    Falls back to raising if the file is missing so the caller can decide
    to build it on the fly.
    """
    path = config.artifacts_root / "btc_5m_preprocessed.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)

    has_label = label_column in df.columns
    _debug_log(
        location="data/dataset.py:load_preprocessed_for_training",
        message="Loaded preprocessed parquet",
        data={
            "path": str(path),
            "n_rows": int(len(df)),
            "columns": list(df.columns),
            "has_label": has_label,
            "label_column": label_column,
        },
        hypothesis_id="H1",
        run_id=run_id,
    )

    X, y = build_feature_matrix(df, label_column=label_column)

    _debug_log(
        location="data/dataset.py:load_preprocessed_for_training",
        message="Built feature matrix from preprocessed parquet",
        data={
            "X_shape": X.shape if isinstance(X, np.ndarray) else None,
            "y_is_none": y is None,
        },
        hypothesis_id="H1",
        run_id=run_id,
    )

    return X, y
