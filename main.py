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


def _open_browser_later(url: str, delay: float = 1.2) -> None:
    """Attempt to auto-open the local Web UI; fail gracefully on headless servers."""
    if os.environ.get("EMTRADER_NO_BROWSER") == "1":
        return

    def _worker() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url, new=2)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    # Deferred imports keep PyInstaller multiprocessing child processes
    # (e.g. NiceGUI's spawned ProcessPoolExecutor / resource_tracker) from
    # loading NiceGUI/FastAPI before multiprocessing.freeze_support() exits.
    import uvicorn

    from core.paths import get_data_dir
    from web.app import create_app

    host = os.environ.get("EMTRADER_HOST", HOST)
    raw_port = os.environ.get("EMTRADER_PORT")
    try:
        preferred_port = int(raw_port) if raw_port else PORT
    except ValueError:
        preferred_port = PORT

    port = _find_available_port(host, preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} is already in use; falling back to {port}.")

    data_dir = get_data_dir()
    url = f"http://{host}:{port}"
    print(f"EMTrader starting on {url}")
    print(f"Persistent data directory: {data_dir}")
    _open_browser_later(url)

    app = create_app()
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
