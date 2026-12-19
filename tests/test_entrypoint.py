"""Tests for PyInstaller-safe entrypoint, single-instance lock, and orphan-process guards."""

from __future__ import annotations

import ast
import multiprocessing
import socket
import threading
import time
from pathlib import Path

import main as entrypoint
from core.process_guard import (
    ParentWatchdog,
    SingleInstanceLock,
    cleanup_child_processes,
)
from web.app import disable_unused_nicegui_process_pool


def _sleep_forever() -> None:
    time.sleep(60)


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
    assert "core.process_guard" not in top_level_imports
    assert "multiprocessing.freeze_support()" in src
    assert 'multiprocessing.current_process().name == "MainProcess"' in src


def test_single_instance_lock_blocks_duplicate_and_releases(tmp_path: Path) -> None:
    lock1 = SingleInstanceLock(tmp_path)
    lock2 = SingleInstanceLock(tmp_path)

    assert lock1.acquire() is True
    lock1.write_instance_info("127.0.0.1", 8000, "http://127.0.0.1:8000")

    try:
        assert lock2.acquire() is False
        info = lock2.read_running_instance()
        assert info is not None
        assert info["url"] == "http://127.0.0.1:8000"
        assert info["port"] == 8000
    finally:
        lock1.release()

    assert not lock1.info_path.exists()
    assert lock2.acquire() is True
    lock2.release()


def test_disable_unused_nicegui_process_pool_prevents_eager_pool_spawn(monkeypatch) -> None:
    from nicegui import run as nicegui_run

    monkeypatch.delenv("EMTRADER_ENABLE_PROCESS_POOL", raising=False)
    nicegui_run.process_pool = None
    disable_unused_nicegui_process_pool()

    nicegui_run.setup()
    assert nicegui_run.process_pool is None


def test_parent_watchdog_triggers_callback_when_parent_gone(monkeypatch) -> None:
    triggered = threading.Event()
    monkeypatch.setattr("core.process_guard.is_parent_alive", lambda _ppid: False)

    watchdog = ParentWatchdog(
        initial_ppid=999999,
        on_parent_exit=triggered.set,
        poll_interval=0.05,
        allow_hard_exit=False,
    )
    watchdog.start()
    try:
        assert triggered.wait(timeout=1.0)
    finally:
        watchdog.stop()


def test_cleanup_child_processes_terminates_active_children() -> None:
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(target=_sleep_forever, daemon=True)
    proc.start()
    assert proc.is_alive()

    cleanup_child_processes(timeout=2.0)
    assert not proc.is_alive()
