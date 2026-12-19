"""EMTrader Zero-CLI-Argument Entry Point.

Launch with simply:
    python main.py
or via the standalone executable:
    ./EMTrader  /  EMTrader.exe
"""

from __future__ import annotations

import multiprocessing
import os
import socket
import threading
import time
import webbrowser

HOST = "127.0.0.1"
PORT = 8000
MAX_PORT_SCAN = 100
GRACEFUL_SHUTDOWN_TIMEOUT = 5


def _is_port_available(host: str, port: int) -> bool:
    """Return True if ``(host, port)`` can be bound for TCP listening."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _find_available_port(host: str, preferred_port: int, max_attempts: int = MAX_PORT_SCAN) -> int:
    """Return ``preferred_port`` if free, otherwise scan upward for an open port."""
    for candidate in range(preferred_port, min(preferred_port + max_attempts, 65536)):
        if _is_port_available(host, candidate):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _open_browser_now(url: str) -> None:
    """Open ``url`` in the local browser unless headless mode is enabled."""
    if os.environ.get("EMTRADER_NO_BROWSER") == "1":
        return
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


def _open_browser_later(url: str, delay: float = 1.2) -> None:
    """Attempt to auto-open the local Web UI; fail gracefully on headless servers."""
    if os.environ.get("EMTRADER_NO_BROWSER") == "1":
        return

    def _worker() -> None:
        time.sleep(delay)
        _open_browser_now(url)

    threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    # Deferred imports keep PyInstaller multiprocessing child processes
    # (e.g. NiceGUI's spawned ProcessPoolExecutor / resource_tracker) from
    # loading NiceGUI/FastAPI before multiprocessing.freeze_support() exits.
    import uvicorn

    from core.paths import get_data_dir
    from core.process_guard import (
        ParentWatchdog,
        SingleInstanceLock,
        cleanup_child_processes,
        install_parent_death_signal,
        install_shutdown_handlers,
        should_watch_parent,
    )
    from web.app import create_app

    data_dir = get_data_dir()
    allow_multi = os.environ.get("EMTRADER_ALLOW_MULTI_INSTANCE") == "1"
    instance_lock: SingleInstanceLock | None = None

    if not allow_multi:
        instance_lock = SingleInstanceLock(data_dir)
        if not instance_lock.acquire():
            running = instance_lock.read_running_instance()
            if running and running.get("url"):
                existing_url = str(running["url"])
                existing_pid = running.get("pid", "unknown")
                print(
                    f"EMTrader is already running at {existing_url} (PID {existing_pid}). "
                    "Opening existing session instead of starting a duplicate process."
                )
                _open_browser_now(existing_url)
            else:
                print("EMTrader is already running in another process; exiting duplicate launch.")
            return

    watchdog: ParentWatchdog | None = None
    try:
        host = os.environ.get("EMTRADER_HOST", HOST)
        raw_port = os.environ.get("EMTRADER_PORT")
        try:
            preferred_port = int(raw_port) if raw_port else PORT
        except ValueError:
            preferred_port = PORT

        port = _find_available_port(host, preferred_port)
        if port != preferred_port:
            print(f"Port {preferred_port} is already in use; falling back to {port}.")

        url = f"http://{host}:{port}"
        print(f"EMTrader starting on {url}")
        print(f"Persistent data directory: {data_dir}")

        app = create_app()
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            reload=False,
            log_level="info",
            timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT,
        )
        server = uvicorn.Server(config)

        def _request_shutdown() -> None:
            server.should_exit = True

        install_shutdown_handlers(_request_shutdown)

        if should_watch_parent():
            initial_ppid = os.getppid()
            install_parent_death_signal(initial_ppid)
            watchdog = ParentWatchdog(
                initial_ppid=initial_ppid,
                on_parent_exit=_request_shutdown,
                force_exit_timeout=float(GRACEFUL_SHUTDOWN_TIMEOUT),
            )
            watchdog.start()

        if instance_lock is not None:
            instance_lock.write_instance_info(host=host, port=port, url=url)

        _open_browser_later(url)
        server.run()
    finally:
        if watchdog is not None:
            watchdog.stop()
        cleanup_child_processes()
        if instance_lock is not None:
            instance_lock.release()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if multiprocessing.current_process().name == "MainProcess":
        main()
