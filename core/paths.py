"""Executable-safe runtime path resolution for EMTrader."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def get_app_root() -> Path:
    """Return the root directory of the application.

    When frozen by PyInstaller (single-file or folder bundle), resolves
    relative to ``sys.executable`` so user data persists across restarts.
    Otherwise resolves relative to the repository root.
    """
    override = os.environ.get("EMTRADER_DATA_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return and ensure the persistent ``data/`` directory exists."""
    data_dir = get_app_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_vault_path(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "vault.enc"


def get_db_path(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "emtrader.db"


def get_strategy_path(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "strategy.json"


def get_settings_path(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "settings.json"


def get_safety_path(data_dir: Path | None = None) -> Path:
    return (data_dir or get_data_dir()) / "safety.json"
