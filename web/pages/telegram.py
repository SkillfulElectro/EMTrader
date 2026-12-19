"""Optional Multi-Bot Telegram Hub configuration page (/telegram)."""

from __future__ import annotations

import uuid

from nicegui import ui

from core.config_schema import TelegramBotChannelConfig
from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/telegram")
    async def telegram_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("Telegram Bots (Optional)", "/telegram")

        with ui.column().classes("w-full p-6 gap-6"):
            # Add New Bot Card
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Add Signal Bot or Log Bot (Live Hot-Reload)").classes("text-lg font-bold")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    bot_kind = ui.select(["signal", "log"], value="signal", label="Bot Lane").classes("w-36")
                    name_in = ui.input("Bot Name", placeholder="Main Signals Bot").classes("w-56")
                    url_in = ui.input("Custom Base URL", value="https://api.telegram.org").classes("w-64")
                    tok_in = ui.input("Bot Token (stored in vault)", password=True, password_toggle_button=True).classes("w-64")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    ch_in = ui.input("Channels / Chat IDs (comma-separated)", placeholder="@mychannel, -100123456789").classes("flex-1 min-w-[260px]")
                    thr_in = ui.input("Thread ID (optional)", placeholder="").classes("w-36")
                    flt_in = ui.input("Filters (comma-separated symbols or log levels)", placeholder="BTC/USDT or ERROR,RISK_VETO").classes("flex-1 min-w-[240px]")

                async def _add_bot() -> None:
                    bot_id = f"tg_{uuid.uuid4().hex[:8]}"
                    sec_key = f"telegram_bot_{bot_id}_token"
                    if tok_in.value:
                        engine.vault.set_secret(sec_key, tok_in.value.strip())
                    channels = [c.strip() for c in (ch_in.value or "").split(",") if c.strip()]
                    filters = [f.strip() for f in (flt_in.value or "").split(",") if f.strip()]
                    thread_val = int(thr_in.value.strip()) if (thr_in.value and thr_in.value.strip().isdigit()) else None

                    cfg = TelegramBotChannelConfig(
                        id=bot_id,
                        name=(name_in.value or bot_id).strip(),
                        enabled=True,
                        base_url=(url_in.value or "https://api.telegram.org").strip(),
                        bot_token_secret_key=sec_key,
                        channel_usernames=channels,
                        thread_id=thread_val,
                        symbols=filters if bot_kind.value == "signal" else [],
                        levels=filters if bot_kind.value == "log" else [],
                    )
                    if bot_kind.value == "signal":
                        engine.settings.telegram.signal_bots.append(cfg)
                    else:
                        engine.settings.telegram.log_bots.append(cfg)
                    engine.save_all_configs()
                    await engine.telegram.reload(engine.settings.telegram)
                    ui.notify(f"Telegram {bot_kind.value} bot added and hot-reloaded.", type="positive")
                    ui.navigate.to("/telegram")

                ui.button("Add & Hot-Reload Bot", icon="add_circle", on_click=_add_bot).props("color=primary")

            # List Signal Bots & Log Bots
            for title, bot_list in [
                ("Signal Bot Channels", engine.settings.telegram.signal_bots),
                ("Log Bot Channels", engine.settings.telegram.log_bots),
            ]:
                with ui.card().classes("w-full p-5 gap-3"):
                    ui.label(title).classes("text-lg font-bold")
                    if not bot_list:
                        ui.label("No bots configured (optional).").classes("text-sm text-slate-400")
                    for idx, b in enumerate(list(bot_list)):
                        hint = engine.vault.get_masked_hint(b.bot_token_secret_key) or "(no token)"
                        with ui.row().classes("w-full items-center justify-between border-b border-slate-800 py-2"):
                            ui.label(
                                f"{b.name} | enabled={b.enabled} | channels={', '.join(b.channel_usernames)} | "
                                f"url={b.base_url} | token={hint}"
                            ).classes("text-sm")
                            with ui.row().classes("gap-2"):
                                async def _test_bot(cfg: TelegramBotChannelConfig = b) -> None:
                                    res = await engine.telegram.send_test_message(cfg)
                                    if res["ok"]:
                                        ui.notify(f"Test sent to {res['sent_to']}", type="positive")
                                    else:
                                        ui.notify(f"Test failed: {res['error']}", type="negative")

                                async def _delete_bot(lst: list[TelegramBotChannelConfig] = bot_list, i: int = idx) -> None:
                                    lst.pop(i)
                                    engine.save_all_configs()
                                    await engine.telegram.reload(engine.settings.telegram)
                                    ui.navigate.to("/telegram")

                                ui.button("Send Test Message", icon="send", on_click=_test_bot).props("color=teal dense")
                                ui.button("Delete", icon="delete", on_click=_delete_bot).props("color=red flat dense")
