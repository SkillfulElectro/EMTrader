"""Process lifecycle guards preventing orphaned or duplicate background EMTrader processes.

Handles:
1. OS-enforced single-instance locking so repeated launches reuse the running server
   instead of stacking background processes on ports 8000, 8001, 8002, ...
2. Parent-process death detection (Linux PR_SET_PDEATHSIG + cross-platform watchdog)
   so PyInstaller ``--onefile`` child processes exit immediately if their parent dies.
3. Terminal/console close handlers (POSIX SIGHUP, Windows CTRL_CLOSE_EVENT / SIGBREAK).
4. Deterministic teardown of any multiprocessing children and NiceGUI worker pools.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Keep a module-level reference to any Windows console control handler so ctypes
# does not garbage-collect the callback while registered.
_WIN_CTRL_HANDLER_REF: Any = None


def is_pyinstaller_onefile_child() -> bool:
    """Return True when running as the inner Python process of a PyInstaller onefile binary."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def should_watch_parent() -> bool:
    """Determine whether parent-process monitoring should be active."""
    override = os.environ.get("EMTRADER_WATCH_PARENT", "").strip().lower()
    if override in {"1", "true", "yes"}:
        return True
    if override in {"0", "false", "no"}:
        return False
    return is_pyinstaller_onefile_child()


def is_parent_alive(initial_ppid: int) -> bool:
    """Return True if ``initial_ppid`` is still the live parent of the current process."""
    if initial_ppid <= 1:
        return False

    if os.name == "nt":
        return _is_windows_pid_alive(initial_ppid)

    # On POSIX, when a parent dies the child is reparented (typically to PID 1 or a subreaper).
    if os.getppid() != initial_ppid:
        return False

    try:
        os.kill(initial_ppid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_windows_pid_alive(pid: int) -> bool:
    """Check whether a Windows process ID is still running."""
    if os.name != "nt":
        return False
    SYNCHRONIZE = 0x00100000
    WAIT_OBJECT_0 = 0x00000000
    WAIT_TIMEOUT = 0x00000102
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            # ERROR_ACCESS_DENIED (5) means process exists but is protected; otherwise it is gone.
            return kernel32.GetLastError() == 5
        try:
            wait_res = kernel32.WaitForSingleObject(handle, 0)
            if wait_res == WAIT_OBJECT_0:
                return False
            if wait_res == WAIT_TIMEOUT:
                return True
            return False
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return True


def install_parent_death_signal(initial_ppid: int | None = None) -> bool:
    """Ask the Linux kernel to send SIGTERM if our parent process dies.

    Returns True if ``PR_SET_PDEATHSIG`` was installed cleanly (or False on non-Linux
    platforms or if the parent already exited before installation).
    """
    if not sys.platform.startswith("linux"):
        return False

    ppid = os.getppid() if initial_ppid is None else initial_ppid
    PR_SET_PDEATHSIG = 1
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        res = libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        if res != 0:
            return False
    except Exception:
        return False

    # Close the race where the parent died right before prctl() ran.
    if os.getppid() != ppid:
        return False
    return True


class ParentWatchdog:
    """Daemon thread that triggers shutdown if the parent process disappears."""

    def __init__(
        self,
        initial_ppid: int,
        on_parent_exit: Callable[[], None],
        poll_interval: float = 1.0,
        force_exit_timeout: float = 5.0,
        allow_hard_exit: bool = True,
    ) -> None:
        self.initial_ppid = initial_ppid
        self._on_parent_exit = on_parent_exit
        self._poll_interval = max(0.05, poll_interval)
        self._force_exit_timeout = max(0.5, force_exit_timeout)
        self._allow_hard_exit = allow_hard_exit
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name="emtrader-parent-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _run(self) -> None:
        while not self._stop_event.wait(self._poll_interval):
            if not is_parent_alive(self.initial_ppid):
                try:
                    self._on_parent_exit()
                except Exception:
                    pass
                if self._allow_hard_exit:
                    if not self._stop_event.wait(self._force_exit_timeout):
                        cleanup_child_processes()
                        os._exit(0)
                return


class SingleInstanceLock:
    """OS-backed exclusive lock preventing duplicate EMTrader server instances.

    The kernel releases the underlying file lock automatically even on SIGKILL or crash,
    so stale lock files never block a fresh launch.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.lock_path = self.data_dir / "emtrader.lock"
        self.info_path = self.data_dir / "emtrader.instance.json"
        self._fd: int | None = None

    @property
    def is_locked(self) -> bool:
        return self._fd is not None

    def acquire(self) -> bool:
        """Attempt to acquire the exclusive instance lock without blocking."""
        if self._fd is not None:
            return True

        self.data_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt

                # Ensure at least 1 byte exists for msvcrt.locking on Windows.
                os.lseek(fd, 0, os.SEEK_SET)
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False

        self._fd = fd
        return True

    def write_instance_info(self, host: str, port: int, url: str) -> None:
        """Persist active server metadata so a second launch can open the running UI."""
        payload = {
            "pid": os.getpid(),
            "host": host,
            "port": port,
            "url": url,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_path = self.info_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.info_path)
        except OSError:
            pass

    def read_running_instance(self) -> dict[str, Any] | None:
        """Read metadata for the currently running EMTrader instance, if available."""
        if not self.info_path.exists():
            return None
        try:
            data = json.loads(self.info_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def release(self) -> None:
        """Release the OS lock and remove instance metadata owned by this PID."""
        if self._fd is None:
            return

        try:
            info = self.read_running_instance()
            if info is None or info.get("pid") == os.getpid():
                self.info_path.unlink(missing_ok=True)
        except OSError:
            pass

        fd = self._fd
        self._fd = None
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass


def install_shutdown_handlers(on_shutdown: Callable[[], None]) -> None:
    """Register OS terminal/console close handlers so closing a window stops the server."""
    if hasattr(signal, "SIGHUP"):
        def _handle_sighup(_signum: int, _frame: Any) -> None:
            on_shutdown()

        try:
            signal.signal(signal.SIGHUP, _handle_sighup)
        except (OSError, ValueError):
            pass

    if os.name == "nt":
        if hasattr(signal, "SIGBREAK"):
            def _handle_sigbreak(_signum: int, _frame: Any) -> None:
                on_shutdown()

            try:
                signal.signal(signal.SIGBREAK, _handle_sigbreak)
            except (OSError, ValueError):
                pass

        # Catch Windows console window close / logoff / shutdown events cleanly.
        global _WIN_CTRL_HANDLER_REF
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            HANDLER_ROUTINE = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

            def _console_ctrl_handler(ctrl_type: int) -> bool:
                # CTRL_C_EVENT=0, CTRL_BREAK_EVENT=1, CTRL_CLOSE_EVENT=2,
                # CTRL_LOGOFF_EVENT=5, CTRL_SHUTDOWN_EVENT=6
                if ctrl_type in {1, 2, 5, 6}:
                    try:
                        on_shutdown()
                    except Exception:
                        pass
                    if ctrl_type in {2, 5, 6}:
                        # Give the server a brief window to flush/close before Windows terminates.
                        cleanup_child_processes()
                        return True
                return False

            _WIN_CTRL_HANDLER_REF = HANDLER_ROUTINE(_console_ctrl_handler)
            kernel32.SetConsoleCtrlHandler(_WIN_CTRL_HANDLER_REF, True)
        except Exception:
            pass


def cleanup_child_processes(timeout: float = 2.0) -> None:
    """Deterministically terminate any lingering multiprocessing children and NiceGUI pools."""
    nicegui_run = sys.modules.get("nicegui.run")
    if nicegui_run is not None:
        pool = getattr(nicegui_run, "process_pool", None)
        if pool is not None:
            try:
                procs = getattr(pool, "_processes", None)
                if isinstance(procs, dict):
                    for proc in list(procs.values()):
                        try:
                            proc.kill()
                        except Exception:
                            pass
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            try:
                nicegui_run.process_pool = None
            except Exception:
                pass

        thread_pool = getattr(nicegui_run, "thread_pool", None)
        if thread_pool is not None:
            try:
                thread_pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    try:
        children = multiprocessing.active_children()
    except Exception:
        children = []

    if not children:
        return

    for child in children:
        try:
            child.terminate()
        except Exception:
            pass

    deadline = time.monotonic() + max(0.1, timeout)
    for child in children:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            child.join(timeout=remaining)
        except Exception:
            pass
        if child.is_alive():
            try:
                child.kill()
                child.join(timeout=0.5)
            except Exception:
                pass


atexit.register(cleanup_child_processes)
