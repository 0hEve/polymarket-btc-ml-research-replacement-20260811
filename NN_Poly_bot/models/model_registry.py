"""
models/model_registry.py — Central model factory.

Usage:
    from NN_Poly_bot.models.model_registry import build_model

    model = build_model(arch_type="gru", input_dim=45, config=cfg)
    model = build_model(arch_type="lstm", input_dim=45, config=cfg, hidden_dim=96)

All architectures share the same forward signature: forward(x) -> Tensor[batch, 1].
"""
from __future__ import annotations

import torch.nn as nn

from NN_Poly_bot.models.sequence_model import SequenceModel
from NN_Poly_bot.models.gru_model import GRUModel
from NN_Poly_bot.models.tcn_model import TCNModel
from NN_Poly_bot.models.cnn_lstm_model import CNNLSTMModel
from NN_Poly_bot.hourly.model_a import TCNTransformerModel, PureTCNDeepModel, PureTransformerModel

ARCH_REGISTRY: dict[str, type[nn.Module]] = {
    "lstm":            SequenceModel,
    "gru":             GRUModel,
    "tcn":             TCNModel,
    "cnn_lstm":        CNNLSTMModel,
    # 1-hour Model A architectures
    "tcn_transformer": TCNTransformerModel,
    "pure_tcn_deep":   PureTCNDeepModel,
    "pure_transformer": PureTransformerModel,
}


def build_model(
    arch_type: str,
    input_dim: int,
    config=None,
    *,
    hidden_dim: int | None = None,
    num_layers: int | None = None,
    dropout: float | None = None,
    use_attention: bool | None = None,
    use_dual_output: bool = False,
) -> nn.Module:
    """
    Instantiate a model by architecture name.

    Parameters are resolved from config if not supplied directly.
    Falls back to "lstm" for unknown arch_type to preserve backward compatibility.

    Args:
        arch_type:      One of "lstm", "gru", "tcn", "cnn_lstm".
        input_dim:      Number of input features.
        config:         Config object; used to read hyperparams when explicit
                        args are not provided.
        hidden_dim:     Override hidden_dim (default: from config or 96).
        num_layers:     Override num_layers (default: from config or 1).
        dropout:        Override dropout (default: from config or 0.5).
        use_attention:  Override use_attention (default: from config or True).
        use_dual_output: Enable dual-output head (default: False).
    """
    arch = arch_type.lower().strip()
    if arch not in ARCH_REGISTRY:
        print(f"  [build_model] Unknown arch '{arch_type}'; falling back to 'lstm'.")
        arch = "lstm"

    train_cfg = config.raw.get("training", {}) if config is not None else {}

    _hidden_dim   = hidden_dim   if hidden_dim   is not None else int(train_cfg.get("hidden_dim",   96))
    _num_layers   = num_layers   if num_layers   is not None else int(train_cfg.get("num_layers",    1))
    _dropout      = dropout      if dropout      is not None else float(train_cfg.get("dropout",    0.5))
    _use_attention= use_attention if use_attention is not None else bool(train_cfg.get("use_attention", True))

    cls = ARCH_REGISTRY[arch]
    return cls(
        input_dim=input_dim,
        hidden_dim=_hidden_dim,
        num_layers=_num_layers,
        dropout=_dropout,
        use_attention=_use_attention,
        use_dual_output=use_dual_output,
    )
