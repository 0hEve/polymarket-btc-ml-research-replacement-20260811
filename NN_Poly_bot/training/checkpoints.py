from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import torch


@dataclass
class Checkpoint:
    state_dict: Dict[str, Any]
    input_dim: int
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    use_attention: bool = False
    use_dual_output: bool = False
    arch_type: str = "lstm"
    model_contract_version: str = ""
    feature_columns_hash: str = ""
    target_type: str = ""


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    input_dim: int,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.1,
    use_attention: bool = False,
    use_dual_output: bool = False,
    arch_type: str = "lstm",
    model_contract_version: str = "",
    feature_columns_hash: str = "",
    target_type: str = "",
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "use_attention": use_attention,
        "use_dual_output": use_dual_output,
        "arch_type": arch_type,
        "model_contract_version": model_contract_version,
        "feature_columns_hash": feature_columns_hash,
        "target_type": target_type,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path) -> Checkpoint:
    data = torch.load(path, map_location="cpu", weights_only=False)

    # Detect actual input_dim from state dict if metadata is corrupted
    # The LSTM weight_ih_l0 has shape [4*hidden_size, input_dim]
    input_dim = int(data["input_dim"])
    hidden_dim = int(data.get("hidden_dim", 64))

    # Try to extract actual input_dim from weights if metadata is corrupted.
    # For CNN-LSTM: cnn.0.weight has shape [hidden_dim, input_dim, kernel] — use that.
    # For LSTM/GRU: lstm.weight_ih_l0 / gru.weight_ih_l0 shape[1] is input_dim.
    # Do NOT use lstm.weight_ih_l0 for CNN-LSTM because the CNN feeds hidden_dim into LSTM.
    state_dict = data["state_dict"]
    if "cnn.0.weight" in state_dict:
        cnn_w = state_dict["cnn.0.weight"]
        # Shape is [out_channels, in_channels, kernel_size]; in_channels == input_dim
        actual_input_dim = cnn_w.shape[1]
        if actual_input_dim != input_dim:
            print(f"  [INFO] Correcting input_dim (cnn): metadata={input_dim}, actual={actual_input_dim}")
            input_dim = actual_input_dim
    elif "cnn_conv1.weight" in state_dict:
        # CNNLSTMModel: first Conv1d takes raw input; lstm input is CNN output (hidden_dim)
        cnn_w = state_dict["cnn_conv1.weight"]
        actual_input_dim = cnn_w.shape[1]
        if actual_input_dim != input_dim:
            print(f"  [INFO] Correcting input_dim (cnn_conv1): metadata={input_dim}, actual={actual_input_dim}")
            input_dim = actual_input_dim
    elif "lstm.weight_ih_l0" in state_dict:
        weight_ih = state_dict["lstm.weight_ih_l0"]
        # Shape is [4*hidden_size, input_dim]; get the last dimension
        actual_input_dim = weight_ih.shape[1]
        if actual_input_dim != input_dim:
            print(f"  [INFO] Correcting input_dim: metadata={input_dim}, actual={actual_input_dim}")
            input_dim = actual_input_dim

    return Checkpoint(
        state_dict=state_dict,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=int(data.get("num_layers", 2)),
        dropout=float(data.get("dropout", 0.1)),
        use_attention=bool(data.get("use_attention", False)),
        use_dual_output=bool(data.get("use_dual_output", False)),
        arch_type=str(data.get("arch_type", "lstm")),
        model_contract_version=str(data.get("model_contract_version", "")),
        feature_columns_hash=str(data.get("feature_columns_hash", "")),
        target_type=str(data.get("target_type", "")),
    )
