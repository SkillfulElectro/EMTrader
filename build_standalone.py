"""PyInstaller single-file standalone executable builder for EMTrader."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import certifi
import nicegui


def build() -> None:
    root = Path(__file__).resolve().parent
    nicegui_dir = Path(nicegui.__file__).resolve().parent
    certifi_pem = Path(certifi.where()).resolve()
    sep = ";" if os.name == "nt" else ":"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        "EMTrader",
        "--add-data",
        f"{nicegui_dir}{sep}nicegui",
        "--add-data",
        f"{certifi_pem}{sep}certifi",
        "--collect-all",
        "nicegui",
        "--collect-submodules",
        "uvicorn",
        "--collect-submodules",
        "ccxt",
        "--hidden-import",
        "_nicegui_worker",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols",
        "--hidden-import",
        "uvicorn.protocols.http",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan",
        "--hidden-import",
        "uvicorn.lifespan.on",
        "--hidden-import",
        "aiosqlite",
        "--hidden-import",
        "cryptography",
        str(root / "main.py"),
    ]

    print("Running PyInstaller build:")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=str(root), check=True)


if __name__ == "__main__":
    build()
