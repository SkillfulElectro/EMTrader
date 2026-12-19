"""Tests for PyInstaller-safe entrypoint and automatic port fallback."""

from __future__ import annotations

import ast
import socket
from pathlib import Path

import main as entrypoint


def test_find_available_port_returns_preferred_when_free() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    selected = entrypoint._find_available_port("127.0.0.1", free_port)
    assert selected == free_port


def test_find_available_port_falls_back_when_occupied() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]

        selected = entrypoint._find_available_port("127.0.0.1", busy_port)
        assert selected != busy_port
        assert 1 <= selected <= 65535


def test_entrypoint_calls_freeze_support_and_defers_heavy_imports() -> None:
    src = Path(entrypoint.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module)

    assert "web.app" not in top_level_imports
    assert "uvicorn" not in top_level_imports
    assert "multiprocessing.freeze_support()" in src
