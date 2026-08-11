from __future__ import annotations

from pathlib import Path

from NN_Poly_bot.config.env import Config


def get_project_root(cfg: Config) -> Path:
    return cfg.project_root


def get_logs_root(cfg: Config) -> Path:
    return cfg.logs_root


def get_data_root(cfg: Config) -> Path:
    return cfg.data_root


def get_full_ticks_dir(cfg: Config) -> Path:
    return cfg.full_ticks_dir


def get_order_books_dir(cfg: Config) -> Path:
    return cfg.order_books_dir


def get_artifacts_root(cfg: Config) -> Path:
    return cfg.artifacts_root
