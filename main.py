"""EMTrader Zero-CLI-Argument Entry Point.

Launch with simply:
    python main.py
or via the standalone executable:
    ./EMTrader  /  EMTrader.exe
"""

from __future__ import annotations

import os
import threading
import time
import webbrowser

import uvicorn

from core.paths import get_data_dir
from web.app import create_app

HOST = "127.0.0.1"
PORT = 8000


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
    data_dir = get_data_dir()
    url = f"http://{HOST}:{PORT}"
    print(f"EMTrader starting on {url}")
    print(f"Persistent data directory: {data_dir}")
    _open_browser_later(url)

    app = create_app()
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
