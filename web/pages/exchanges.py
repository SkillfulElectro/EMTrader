"""Exchanges configuration page (/exchanges) — Nobitex, CCXT, and Paper Broker."""

from __future__ import annotations

from nicegui import ui

from core.config_schema import CCXTAccountConfig
from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/exchanges")
    async def exchanges_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("Exchanges (Nobitex & CCXT)", "/exchanges")
        nb = engine.settings.nobitex

        with ui.column().classes("w-full p-6 gap-6"):
            # Nobitex Card
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Nobitex Native Exchange (Spot + Margin Long/Short)").classes("text-lg font-bold")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    nb_en = ui.switch("Enable Nobitex", value=nb.enabled)
                    nb_ro = ui.switch("Read-Only Mode (block order/transfer mutations)", value=nb.read_only)
                    nb_env = ui.select(["mainnet", "testnet", "custom"], value=nb.environment, label="Environment").classes("w-40")
                    nb_auth = ui.select(["none", "token", "ed25519"], value=nb.auth_mode, label="Auth Mode").classes("w-40")
                    nb_unit = ui.select(["IRT", "RLS"], value=nb.display_rial_unit, label="Rial Display Unit (1 IRT = 10 RLS)").classes("w-52")

                with ui.row().classes("w-full gap-3 flex-wrap"):
                    nb_rest = ui.input("Custom REST URL", value=nb.custom_rest_url, placeholder="https://apiv2.nobitex.ir").classes("flex-1 min-w-[240px]")
                    nb_ws = ui.input("Custom WS URL", value=nb.custom_ws_url, placeholder="wss://ws.nobitex.ir/connection/websocket").classes("flex-1 min-w-[240px]")
                    nb_proxy = ui.input("HTTP/SOCKS5 Proxy URL", value=nb.proxy_url, placeholder="socks5://127.0.0.1:1080").classes("w-64")

                tok_hint = engine.vault.get_masked_hint(nb.token_secret_key) or "(not set)"
                pub_hint = engine.vault.get_masked_hint(nb.public_key_secret_key) or "(not set)"
                priv_hint = engine.vault.get_masked_hint(nb.private_key_secret_key) or "(not set)"
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    nb_tok = ui.input(f"User Token (saved: {tok_hint})", password=True, password_toggle_button=True).classes("w-64")
                    nb_pub = ui.input(f"Ed25519 Public Key (saved: {pub_hint})", password=True, password_toggle_button=True).classes("w-64")
                    nb_priv = ui.input(f"Ed25519 Private Key (saved: {priv_hint})", password=True, password_toggle_button=True).classes("w-64")

                market_out = ui.label("").classes("text-xs text-slate-300")

                def _save_nobitex() -> None:
                    nb.enabled = bool(nb_en.value)
                    nb.read_only = bool(nb_ro.value)
                    nb.environment = nb_env.value
                    nb.auth_mode = nb_auth.value
                    nb.display_rial_unit = nb_unit.value
                    nb.custom_rest_url = (nb_rest.value or "").strip()
                    nb.custom_ws_url = (nb_ws.value or "").strip()
                    nb.proxy_url = (nb_proxy.value or "").strip()
                    if nb_tok.value:
                        engine.vault.set_secret(nb.token_secret_key, nb_tok.value.strip())
                    if nb_pub.value:
                        engine.vault.set_secret(nb.public_key_secret_key, nb_pub.value.strip())
                    if nb_priv.value:
                        engine.vault.set_secret(nb.private_key_secret_key, nb_priv.value.strip())
                    engine.save_all_configs()
                    ui.notify("Nobitex settings saved to encrypted vault.", type="positive")
                    ui.navigate.to("/exchanges")

                async def _test_nobitex() -> None:
                    try:
                        res = await engine.nobitex.test_connection()
                        ui.notify(
                            f"Nobitex {res['environment']}: ok={res['ok']} ({res['latency_ms']}ms, auth={res['auth_ok']})",
                            type="positive" if res["ok"] else "negative",
                        )
                    except Exception as exc:
                        ui.notify(f"Nobitex connection failed: {exc}", type="negative")

                async def _browse_margin() -> None:
                    try:
                        res = await engine.nobitex.list_margin_markets()
                        markets = list((res.get("markets") or {}).keys())[:20]
                        market_out.set_text(f"Nobitex Margin Markets ({len(markets)} shown): {', '.join(markets) or 'None'}")
                    except Exception as exc:
                        market_out.set_text(f"Error loading margin markets: {exc}")

                async def _browse_api_pairs() -> None:
                    try:
                        pairs, tfs = await engine.fetch_exchange_pairs("nobitex")
                        preview = ", ".join(item.symbol for item in pairs[:25])
                        market_out.set_text(
                            f"Nobitex API Pairs ({len(pairs)} live, showing 25): {preview or 'None'} | Timeframes: {', '.join(tfs)}"
                        )
                    except Exception as exc:
                        market_out.set_text(f"Error loading Nobitex API pairs: {exc}")

                with ui.row().classes("gap-3 flex-wrap"):
                    ui.button("Save Nobitex Settings", icon="save", on_click=_save_nobitex).props("color=primary")
                    ui.button("Test Connection", icon="wifi_tethering", on_click=_test_nobitex).props("color=teal")
                    ui.button("Browse API Pairs", icon="cloud_download", on_click=_browse_api_pairs).props("flat")
                    ui.button("Browse Margin Markets", icon="list", on_click=_browse_margin).props("flat")
                    ui.button("Configure Active Pairs & Timeframes", icon="tune", on_click=lambda: ui.navigate.to("/strategy")).props("color=sky flat")

            # CCXT Exchanges Card
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("CCXT Global Exchanges (Spot & Perpetual Futures)").classes("text-lg font-bold")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    cx_id = ui.input("Account ID", placeholder="binance_main").classes("w-44")
                    cx_ex = ui.input("Exchange ID (ccxt)", value="binance").classes("w-40")
                    cx_type = ui.select(["spot", "swap", "future"], value="spot", label="Default Type").classes("w-36")
                    cx_sb = ui.switch("Sandbox / Testnet", value=True)
                    cx_ro = ui.switch("Read-Only", value=True)
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    cx_key = ui.input("API Key (vault)", password=True, password_toggle_button=True).classes("w-56")
                    cx_sec = ui.input("API Secret (vault)", password=True, password_toggle_button=True).classes("w-56")
                    cx_pw = ui.input("Passphrase (optional)", password=True, password_toggle_button=True).classes("w-48")
                    cx_proxy = ui.input("Proxy URL", placeholder="http://127.0.0.1:8080").classes("w-56")

                def _save_ccxt() -> None:
                    aid = (cx_id.value or "").strip()
                    if not aid:
                        ui.notify("Account ID is required.", type="negative")
                        return
                    k_key = f"ccxt_{aid}_api_key"
                    s_key = f"ccxt_{aid}_secret"
                    p_key = f"ccxt_{aid}_password"
                    if cx_key.value:
                        engine.vault.set_secret(k_key, cx_key.value.strip())
                    if cx_sec.value:
                        engine.vault.set_secret(s_key, cx_sec.value.strip())
                    if cx_pw.value:
                        engine.vault.set_secret(p_key, cx_pw.value.strip())
                    engine.settings.ccxt_accounts[aid] = CCXTAccountConfig(
                        account_id=aid,
                        exchange_id=(cx_ex.value or "binance").strip().lower(),
                        enabled=True,
                        sandbox=bool(cx_sb.value),
                        read_only=bool(cx_ro.value),
                        default_type=cx_type.value,
                        proxy_url=(cx_proxy.value or "").strip(),
                        api_key_secret_key=k_key,
                        secret_secret_key=s_key,
                        password_secret_key=p_key,
                    )
                    engine.save_all_configs()
                    ui.notify(f"Saved CCXT account '{aid}'.", type="positive")
                    ui.navigate.to("/exchanges")

                ui.button("Save CCXT Exchange", icon="add_circle", on_click=_save_ccxt).props("color=primary")

                for aid, cfg in list(engine.settings.ccxt_accounts.items()):
                    hint = engine.vault.get_masked_hint(cfg.api_key_secret_key) or "(no key)"
                    with ui.row().classes("w-full items-center justify-between border-b border-slate-800 py-1"):
                        ui.label(
                            f"{aid} ({cfg.exchange_id} | {cfg.default_type} | sandbox={cfg.sandbox} | read_only={cfg.read_only} | key={hint})"
                        ).classes("text-sm")
                        ui.button(
                            "Delete",
                            icon="delete",
                            on_click=lambda a=aid: (engine.settings.ccxt_accounts.pop(a, None), engine.save_all_configs(), ui.navigate.to("/exchanges")),
                        ).props("color=red flat dense")

            # Paper Trading Wallet Card
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Paper Trading & Shadow Wallet Settings").classes("text-lg font-bold")
                with ui.row().classes("gap-3 flex-wrap"):
                    usdt_in = ui.number("Initial USDT Balance", value=engine.settings.paper_initial_usdt, min=10.0).classes("w-52")
                    irt_in = ui.number("Initial IRT Balance", value=engine.settings.paper_initial_irt, min=0.0).classes("w-56")

                async def _reset_paper() -> None:
                    engine.settings.paper_initial_usdt = float(usdt_in.value or 10_000.0)
                    engine.settings.paper_initial_irt = float(irt_in.value or 0.0)
                    engine.save_all_configs()
                    await engine.reset_paper_wallet()
                    ui.notify("Paper wallet reset with new starting balances.", type="positive")

                ui.button("Save & Reset Paper Wallet", icon="restart_alt", on_click=_reset_paper).props("color=amber")
