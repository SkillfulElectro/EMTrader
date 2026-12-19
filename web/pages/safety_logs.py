"""Hard Safety Limits & Structured Audit Logs page (/safety)."""

from __future__ import annotations

from nicegui import ui

from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/safety")
    async def safety_logs_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("Hard Safety Limits & Audit Logs", "/safety")
        sf = engine.safety

        with ui.column().classes("w-full p-6 gap-6"):
            # Local Hard Risk Firewall Caps (Never Exported)
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Local Hard Risk Firewall (Non-Exportable)").classes("text-lg font-bold")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    dl_in = ui.number("Max Daily Loss %", value=sf.max_daily_loss_pct, min=0.1, max=50.0, step=0.5).classes("w-44")
                    dd_in = ui.number("Max Drawdown %", value=sf.max_drawdown_pct, min=1.0, max=80.0, step=1.0).classes("w-44")
                    pos_in = ui.number("Max Open Positions", value=sf.max_open_positions, min=1, max=100, step=1).classes("w-44")
                    grp_in = ui.number("Max / Correlation Group", value=sf.max_per_correlation_group, min=1, max=50, step=1).classes("w-48")
                    lev_in = ui.number("Max Leverage", value=sf.max_leverage, min=1.0, max=125.0, step=0.5).classes("w-40")
                    rpt_in = ui.number("Max Risk / Trade %", value=sf.max_risk_per_trade_pct, min=0.1, max=25.0, step=0.25).classes("w-44")

                with ui.row().classes("gap-4 flex-wrap"):
                    spot_sw = ui.switch("Enforce Spot No-Short Rule", value=sf.enforce_spot_no_short)
                    sh_sw = ui.switch("Force Shadow Mode on Config Import", value=sf.force_shadow_on_import)
                    fc_sw = ui.switch("Keep Firewall Active under Full Control (L5)", value=sf.keep_firewall_under_full_control)

                async def _save_safety() -> None:
                    sf.max_daily_loss_pct = float(dl_in.value or 3.0)
                    sf.max_drawdown_pct = float(dd_in.value or 12.0)
                    sf.max_open_positions = int(pos_in.value or 5)
                    sf.max_per_correlation_group = int(grp_in.value or 2)
                    sf.max_leverage = float(lev_in.value or 5.0)
                    sf.max_risk_per_trade_pct = float(rpt_in.value or 2.0)
                    sf.enforce_spot_no_short = bool(spot_sw.value)
                    sf.force_shadow_on_import = bool(sh_sw.value)
                    sf.keep_firewall_under_full_control = bool(fc_sw.value)
                    engine.save_all_configs()
                    await engine.db.log_event("INFO", "SAFETY", "Updated local Hard Risk Firewall limits.")
                    ui.notify("Hard Safety limits saved.", type="positive")

                ui.button("Save Hard Safety Limits", icon="shield", on_click=_save_safety).props("color=primary")

            # Live Structured Audit Logs
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Structured Audit Logs").classes("text-lg font-bold")
                lvl_sel = ui.select(["ALL", "INFO", "WARN", "ERROR", "RISK_VETO", "AI_EDIT", "LIQUIDATION"], value="ALL", label="Filter Level").classes("w-48")
                table_holder = ui.column().classes("w-full")

                async def _refresh_logs() -> None:
                    table_holder.clear()
                    rows = await engine.db.fetch_logs(level=lvl_sel.value, limit=100)
                    with table_holder:
                        ui.table(
                            columns=[
                                {"name": "ts", "label": "UTC Time", "field": "ts"},
                                {"name": "level", "label": "Level", "field": "level"},
                                {"name": "category", "label": "Category", "field": "category"},
                                {"name": "message", "label": "Message", "field": "message"},
                            ],
                            rows=[
                                {
                                    "ts": r["ts"][:19],
                                    "level": r["level"],
                                    "category": r["category"],
                                    "message": r["message"],
                                }
                                for r in rows
                            ],
                        ).classes("w-full")

                lvl_sel.on_value_change(lambda _: _refresh_logs())
                await _refresh_logs()
