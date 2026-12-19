"""FastAPI + NiceGUI Web Application for EMTrader (PyInstaller-safe, reload=False)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI
from nicegui import ui

from core.config_schema import AI_LEVEL_META
from core.engine import EMTraderEngine
from core.process_guard import cleanup_child_processes

_engine: EMTraderEngine | None = None


def disable_unused_nicegui_process_pool() -> None:
    """Prevent NiceGUI from eagerly spawning an unused ProcessPoolExecutor / resource_tracker.

    EMTrader does not use ``nicegui.run.cpu_bound()``. Disabling NiceGUI's eager
    ``run.setup()`` avoids spawning extra PyInstaller child processes (and
    ``multiprocessing.resource_tracker``) that can linger after shutdown.
    Set ``EMTRADER_ENABLE_PROCESS_POOL=1`` to opt back into NiceGUI's process pool.
    """
    if os.environ.get("EMTRADER_ENABLE_PROCESS_POOL") == "1":
        return

    try:
        from nicegui import run as nicegui_run
    except Exception:
        return

    if not getattr(nicegui_run, "_emtrader_pool_disabled", False):
        def _noop_setup() -> None:
            return None

        nicegui_run.setup = _noop_setup
        nicegui_run._emtrader_pool_disabled = True  # type: ignore[attr-defined]

    pool = getattr(nicegui_run, "process_pool", None)
    if pool is not None:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        nicegui_run.process_pool = None


def get_engine() -> EMTraderEngine:
    global _engine
    if _engine is None:
        _engine = EMTraderEngine()
    return _engine


def set_engine(engine: EMTraderEngine) -> None:
    global _engine
    _engine = engine


def render_shell(title: str, active_path: str) -> EMTraderEngine:
    """Render shared responsive dark/light navigation header & drawer for authenticated pages."""
    engine = get_engine()
    dark = ui.dark_mode(value=engine.settings.dark_mode)

    nav_items = [
        ("Overview", "/", "dashboard"),
        ("AI Providers & Authority", "/ai", "psychology"),
        ("Exchanges (Nobitex & CCXT)", "/exchanges", "currency_exchange"),
        ("Strategy & MTF", "/strategy", "tune"),
        ("AI Learning & Ledger", "/learning", "auto_graph"),
        ("Telegram Bots", "/telegram", "send"),
        ("Safety Limits & Logs", "/safety", "shield"),
    ]

    with ui.header().classes("items-center justify-between px-4 bg-slate-900 text-white"):
        with ui.row().classes("items-center gap-3"):
            ui.button(icon="menu", on_click=lambda: drawer.toggle()).props("flat color=white")
            ui.label("EMTrader").classes("text-lg font-bold tracking-wide")
            ui.label(f"/ {title}").classes("text-sm text-slate-300")

        with ui.row().classes("items-center gap-2"):
            lvl = engine.settings.ai_authority_level
            lvl_name = AI_LEVEL_META.get(lvl, {}).get("name", f"Level {lvl}")
            badge_color = "red" if lvl == 5 else ("amber" if lvl >= 3 else "blue")
            ui.badge(f"AI L{lvl}: {lvl_name}", color=badge_color).classes("px-2 py-1 text-xs")

            mode_badge = engine.settings.execution_mode.upper()
            ui.badge(mode_badge, color="teal" if mode_badge == "PAPER" else "purple").classes("px-2 py-1 text-xs")

            async def _toggle_kill_switch() -> None:
                new_state = not engine.safety.emergency_kill_switch
                await engine.trigger_kill_switch(new_state)
                ui.notify(
                    "EMERGENCY KILL SWITCH ACTIVATED — All trading halted!" if new_state else "Kill Switch cleared.",
                    type="negative" if new_state else "positive",
                )
                ui.navigate.to(active_path)

            ks_active = engine.safety.emergency_kill_switch
            ui.button(
                "KILL SWITCH: ON" if ks_active else "KILL SWITCH",
                icon="dangerous",
                on_click=_toggle_kill_switch,
            ).props(f"color={'red' if ks_active else 'deep-orange'} dense").classes("font-bold")

            def _toggle_theme() -> None:
                dark.toggle()
                engine.settings.dark_mode = bool(dark.value)
                engine.save_all_configs()

            ui.button(icon="dark_mode", on_click=_toggle_theme).props("flat color=white dense")

            def _lock_vault() -> None:
                engine.vault.lock()
                ui.notify("Vault locked. Trading paused.", type="warning")
                ui.navigate.to("/unlock")

            ui.button("Lock", icon="lock", on_click=_lock_vault).props("flat color=white dense")

    with ui.left_drawer(value=True).classes("bg-slate-950 text-slate-100 p-3") as drawer:
        ui.label("NAVIGATION").classes("text-xs font-semibold text-slate-400 px-2 pb-2")
        for label, path, icon_name in nav_items:
            is_active = path == active_path
            btn = ui.button(label, icon=icon_name, on_click=lambda p=path: ui.navigate.to(p)).props(
                f"flat align=left color={'primary' if is_active else 'white'}"
            ).classes("w-full justify-start mb-1")
            if is_active:
                btn.classes("bg-slate-800 rounded")

    return engine


def require_unlocked_or_redirect() -> bool:
    """Redirect to /setup or /unlock if vault is not ready. Returns True when unlocked."""
    engine = get_engine()
    if not engine.vault.exists:
        ui.navigate.to("/setup")
        return False
    if not engine.vault.is_unlocked:
        ui.navigate.to("/unlock")
        return False
    return True


def create_app(engine: EMTraderEngine | None = None) -> FastAPI:
    if engine is not None:
        set_engine(engine)

    disable_unused_nicegui_process_pool()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        eng = get_engine()
        await eng.start()
        try:
            yield
        finally:
            try:
                await eng.shutdown()
            finally:
                cleanup_child_processes()

    app = FastAPI(title="EMTrader", version="1.0.0", lifespan=lifespan)

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        eng = get_engine()
        return {
            "status": "ok",
            "app": "EMTrader",
            "vault_exists": eng.vault.exists,
            "vault_unlocked": eng.vault.is_unlocked,
            "trading_active": eng.is_trading_active,
            "execution_mode": eng.settings.execution_mode,
            "ai_authority_level": eng.settings.ai_authority_level,
            "kill_switch": eng.safety.emergency_kill_switch,
        }

    # Register all NiceGUI pages
    from web.pages import (
        ai_settings,
        auth,
        dashboard,
        exchanges,
        learning,
        safety_logs,
        strategy,
        telegram,
    )

    auth.register_pages()
    dashboard.register_pages()
    ai_settings.register_pages()
    exchanges.register_pages()
    strategy.register_pages()
    learning.register_pages()
    telegram.register_pages()
    safety_logs.register_pages()

    ui.run_with(app, title="EMTrader — AI-Supervised Quant Trading", dark=True)
    return app
