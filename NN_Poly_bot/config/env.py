from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, Dict

import yaml


def _find_nn_poly_bot_root() -> Path:
    """Find the NN_Poly_bot directory by searching up from this file.

    This file is at: <nn_poly_bot_root>/config/env.py
    Returns the parent of NN_Poly_bot (where btc_5m_logs is located).
    """
    current = Path(__file__).resolve()
    # Walk up: env.py -> config -> NN_Poly_bot -> (project root)
    nn_poly_bot = current.parent.parent  # config/env.py -> NN_Poly_bot
    project_root = nn_poly_bot.parent     # NN_Poly_bot -> project root
    return project_root


@dataclasses.dataclass
class Config:
    raw: Dict[str, Any]
    _project_root: Path = dataclasses.field(default_factory=_find_nn_poly_bot_root)

    @property
    def project_root(self) -> Path:
        """Root directory containing both NN_Poly_bot/ and btc_5m_logs/."""
        return self._project_root

    @property
    def nn_poly_bot_root(self) -> Path:
        """NN_Poly_bot directory."""
        return self.project_root / "NN_Poly_bot"

    @property
    def logs_root(self) -> Path:
        return self.project_root / "logs"

    @property
    def data_root(self) -> Path:
        return self.logs_root / "btc_5m_logs"

    @property
    def dashboard_state_dir(self) -> Path:
        return self.project_root / "dashboard" / "state"

    @property
    def full_ticks_dir(self) -> Path:
        return self.data_root / "full_ticks"

    @property
    def order_books_dir(self) -> Path:
        return self.data_root / "order_books"

    @property
    def binance_ticks_dir(self) -> Path:
        return self.data_root / "Binance_5m_btcusd_ticks"

    @property
    def binance_ob_dir(self) -> Path:
        return self.data_root / "Binance_5m_btcusd_ob"

    @property
    def chainlink_prices_path(self) -> Path:
        return self.data_root / "chainlink_prices.json"

    @property
    def artifacts_root(self) -> Path:
        """Artifacts stored in NN_Poly_bot/artifacts."""
        return self.nn_poly_bot_root / "artifacts"


_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _get_nested(config: Dict[str, Any], path: str) -> Any:
    cur: Any = config
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"Unknown config reference '{path}'")
        cur = cur[part]
    return cur


def _expand_value(value: Any, root: Dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {k: _expand_value(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_value(v, root) for v in value]
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            ref_path = match.group(1)
            ref_value = _get_nested(root, ref_path)
            return str(ref_value)

        return _VAR_PATTERN.sub(repl, value)
    return value


def load_config(path: Path | None = None) -> Config:
    """Load YAML config into a Config dataclass.

    Paths are auto-detected from NN_Poly_bot location; YAML can still use
    ${paths.artifacts_root} for log paths.
    """
    if path is None:
        path = Path(__file__).with_name("default_config.yaml")

    with path.open("r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    # Inject auto-detected paths before expansion
    project_root = _find_nn_poly_bot_root()
    nn_poly_root = project_root / "NN_Poly_bot"

    if "paths" not in raw or raw["paths"] is None:
        raw["paths"] = {}
    raw["paths"]["artifacts_root"] = str(nn_poly_root / "artifacts")

    # Expand any remaining ${...} references (for non-path config values)
    expanded: Dict[str, Any] = raw
    for _ in range(5):
        new_expanded = _expand_value(expanded, expanded)
        if new_expanded == expanded:
            break
        expanded = new_expanded

    return Config(raw=expanded)
