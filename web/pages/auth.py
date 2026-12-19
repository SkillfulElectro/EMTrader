"""Vault Setup (/setup) and Unlock (/unlock) pages."""

from __future__ import annotations

from nicegui import ui

from core.vault import VaultAuthError, VaultError
from web.app import get_engine


def register_pages() -> None:
    @ui.page("/setup")
    def setup_page() -> None:
        engine = get_engine()
        ui.dark_mode(value=True)
        if engine.vault.exists and engine.vault.is_unlocked:
            ui.navigate.to("/")
            return

        with ui.column().classes("w-full min-h-screen items-center justify-center p-6"):
            with ui.card().classes("w-full max-w-md p-6 gap-4"):
                ui.label("EMTrader — First-Time Vault Setup").classes("text-2xl font-bold")
                ui.label(
                    "Set a Master Password to encrypt your local secret vault (data/vault.enc) "
                    "using Scrypt + Fernet. No plaintext API keys or tokens are ever stored on disk."
                ).classes("text-sm text-slate-400")

                pw1 = ui.input("Master Password (min 6 chars)", password=True, password_toggle_button=True).classes("w-full")
                pw2 = ui.input("Confirm Master Password", password=True, password_toggle_button=True).classes("w-full")

                async def _create_vault() -> None:
                    if not pw1.value or len(pw1.value) < 6:
                        ui.notify("Password must be at least 6 characters.", type="negative")
                        return
                    if pw1.value != pw2.value:
                        ui.notify("Passwords do not match.", type="negative")
                        return
                    try:
                        engine.vault.initialize(pw1.value)
                        await engine.on_vault_unlocked()
                        ui.notify("Encrypted vault created and unlocked!", type="positive")
                        ui.navigate.to("/")
                    except VaultError as exc:
                        ui.notify(str(exc), type="negative")

                ui.button("Create Encrypted Vault", icon="vpn_key", on_click=_create_vault).props("color=primary").classes("w-full")

    @ui.page("/unlock")
    def unlock_page() -> None:
        engine = get_engine()
        ui.dark_mode(value=True)
        if not engine.vault.exists:
            ui.navigate.to("/setup")
            return
        if engine.vault.is_unlocked:
            ui.navigate.to("/")
            return

        with ui.column().classes("w-full min-h-screen items-center justify-center p-6"):
            with ui.card().classes("w-full max-w-md p-6 gap-4"):
                ui.label("Unlock EMTrader Vault").classes("text-2xl font-bold")
                ui.label("Trading remains paused until you unlock your encrypted local vault.").classes("text-sm text-slate-400")
                pw = ui.input("Master Password", password=True, password_toggle_button=True).classes("w-full")

                async def _unlock() -> None:
                    try:
                        engine.vault.unlock(pw.value or "")
                        await engine.on_vault_unlocked()
                        ui.notify("Vault unlocked!", type="positive")
                        ui.navigate.to("/")
                    except (VaultAuthError, VaultError) as exc:
                        ui.notify(str(exc), type="negative")

                ui.button("Unlock Vault", icon="lock_open", on_click=_unlock).props("color=primary").classes("w-full")
