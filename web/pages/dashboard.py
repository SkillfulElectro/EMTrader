"""Overview & Paper/Live Trading Dashboard (/)."""

from __future__ import annotations

from nicegui import ui

from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/")
    async def dashboard_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("Overview & Trading", "/")

        balances = await engine.paper_broker.fetch_balances()
        positions = await engine.paper_broker.fetch_open_positions()
        signals = await engine.db.fetch_signals(limit=15)
        equity_pts = await engine.db.fetch_equity_curve("control", limit=60)
        total_eq = await engine.paper_broker.compute_total_equity("USDT")
        active_pairs = engine.get_active_pairs()
        tf = engine.settings.active_timeframes

        with ui.column().classes("w-full p-6 gap-4"):
            # Top KPI row
            with ui.row().classes("w-full gap-4 flex-wrap"):
                with ui.card().classes("flex-1 min-w-[200px] p-4"):
                    ui.label("Paper Equity (USDT)").classes("text-xs text-slate-400")
                    ui.label(f"${total_eq:,.2f}").classes("text-2xl font-bold text-emerald-400")
                with ui.card().classes("flex-1 min-w-[200px] p-4"):
                    ui.label("Open Positions").classes("text-xs text-slate-400")
                    ui.label(str(len(positions))).classes("text-2xl font-bold")
                with ui.card().classes("flex-1 min-w-[200px] p-4"):
                    ui.label("Active API Pairs").classes("text-xs text-slate-400")
                    ui.label(f"{len(active_pairs)} ({tf.regime}/{tf.setup}/{tf.entry})").classes(
                        f"text-xl font-bold {'text-sky-400' if active_pairs else 'text-amber-400'}"
                    )
                with ui.card().classes("flex-1 min-w-[200px] p-4"):
                    ui.label("Execution Mode").classes("text-xs text-slate-400")
                    ui.label(engine.settings.execution_mode.upper()).classes("text-2xl font-bold text-sky-400")
                with ui.card().classes("flex-1 min-w-[200px] p-4"):
                    ui.label("Engine Status").classes("text-xs text-slate-400")
                    status_txt = "ACTIVE" if engine.is_trading_active else "PAUSED"
                    ui.label(status_txt).classes(
                        f"text-2xl font-bold {'text-emerald-400' if engine.is_trading_active else 'text-rose-400'}"
                    )

            # Action bar
            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                mode_sel = ui.select(
                    ["paper", "shadow", "live"],
                    value=engine.settings.execution_mode,
                    label="Execution Mode",
                ).classes("w-44")

                def _save_mode() -> None:
                    engine.settings.execution_mode = mode_sel.value
                    engine.save_all_configs()
                    ui.notify(f"Execution mode set to {mode_sel.value.upper()}", type="positive")
                    ui.navigate.to("/")

                ui.button("Apply Mode", on_click=_save_mode).props("color=primary dense")

                async def _run_active_cycle() -> None:
                    results = await engine.run_active_pairs_cycle()
                    if not results:
                        ui.notify("No active API pairs evaluated.", type="warning")
                        return
                    executed_cnt = sum(1 for r in results if r.get("executed"))
                    summary_parts = []
                    for r in results[:5]:
                        sym = r.get("symbol") or "Engine"
                        sig = r.get("signal")
                        act = sig.action.value if sig else r.get("reason", "N/A")
                        summary_parts.append(f"{sym}: {act}")
                    msg = f"Evaluated {len(results)} pair(s) ({executed_cnt} executed) — " + " | ".join(summary_parts)
                    ui.notify(msg, type="positive" if executed_cnt else "info")
                    ui.navigate.to("/")

                if active_pairs:
                    ui.button(
                        f"Run Quant Cycle ({len(active_pairs)} API Pair{'s' if len(active_pairs) != 1 else ''})",
                        icon="play_arrow",
                        on_click=_run_active_cycle,
                    ).props("color=teal dense")
                else:
                    ui.button(
                        "Select API Pairs & Timeframes",
                        icon="tune",
                        on_click=lambda: ui.navigate.to("/strategy"),
                    ).props("color=amber dense")

            # Active API Pairs strip
            with ui.card().classes("w-full p-4"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Active API Pairs & Timeframes").classes("text-base font-semibold")
                    ui.button("Manage Pairs & Timeframes", icon="edit", on_click=lambda: ui.navigate.to("/strategy")).props("flat dense")
                if not active_pairs:
                    ui.label(
                        "No API pairs selected. EMTrader does not trade hardcoded default pairs — "
                        "go to Strategy & MTF to fetch pairs from Nobitex or a CCXT exchange API."
                    ).classes("text-sm text-amber-400")
                else:
                    with ui.row().classes("w-full gap-2 flex-wrap"):
                        for p in active_pairs:
                            ptf = engine.resolve_pair_timeframes(p)
                            ui.badge(
                                f"{p.symbol} ({p.source} | {p.market_type} | {ptf.regime}/{ptf.setup}/{ptf.entry})",
                                color="teal",
                            ).classes("px-2 py-1 text-xs")

            # Equity Curve Chart
            with ui.card().classes("w-full p-4"):
                ui.label("Equity Curve (Control Account)").classes("text-base font-semibold mb-2")
                labels = [pt["ts"][11:19] for pt in equity_pts] or ["Now"]
                values = [round(float(pt["equity"]), 2) for pt in equity_pts] or [round(total_eq, 2)]
                ui.echart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "xAxis": {"type": "category", "data": labels},
                        "yAxis": {"type": "value", "scale": True},
                        "series": [{"type": "line", "data": values, "smooth": True, "areaStyle": {}}],
                    }
                ).classes("w-full h-56")

            # Balances & Open Positions
            with ui.row().classes("w-full gap-4 flex-wrap"):
                with ui.card().classes("flex-1 min-w-[300px] p-4"):
                    ui.label("Spot & Collateral Balances").classes("text-base font-semibold mb-2")
                    bal_rows = [
                        {"asset": b.asset, "free": f"{b.free:,.6g}", "locked": f"{b.locked:,.6g}"}
                        for b in balances
                    ]
                    ui.table(
                        columns=[
                            {"name": "asset", "label": "Asset", "field": "asset"},
                            {"name": "free", "label": "Free", "field": "free"},
                            {"name": "locked", "label": "Locked", "field": "locked"},
                        ],
                        rows=bal_rows,
                    ).classes("w-full")

                with ui.card().classes("flex-2 min-w-[420px] p-4"):
                    ui.label("Open Futures / Margin Positions").classes("text-base font-semibold mb-2")
                    pos_rows = []
                    for p in positions:
                        dist_pct = (
                            abs(p.mark_price - p.liquidation_price) / max(1e-9, p.mark_price) * 100.0
                        )
                        pos_rows.append(
                            {
                                "symbol": p.symbol,
                                "side": f"{p.side.upper()} {p.leverage:.1f}x",
                                "entry": f"{p.entry_price:,.4f}",
                                "mark": f"{p.mark_price:,.4f}",
                                "pnl": f"{p.unrealized_pnl:+,.2f}",
                                "liq_dist": f"{dist_pct:.1f}%",
                            }
                        )
                    ui.table(
                        columns=[
                            {"name": "symbol", "label": "Symbol", "field": "symbol"},
                            {"name": "side", "label": "Side", "field": "side"},
                            {"name": "entry", "label": "Entry", "field": "entry"},
                            {"name": "mark", "label": "Mark", "field": "mark"},
                            {"name": "pnl", "label": "uPnL", "field": "pnl"},
                            {"name": "liq_dist", "label": "Liq Dist", "field": "liq_dist"},
                        ],
                        rows=pos_rows,
                    ).classes("w-full")

            # Recent Signal Feed
            with ui.card().classes("w-full p-4"):
                ui.label("Recent Unified Signal Feed").classes("text-base font-semibold mb-2")
                sig_rows = [
                    {
                        "time": s["created_at"][:19],
                        "symbol": s["symbol"],
                        "market": s["market_type"],
                        "action": s["action"],
                        "price": f"{float(s['entry_price']):,.4f}",
                        "conf": f"{float(s['confidence']) * 100:.0f}%",
                        "status": s["status"],
                    }
                    for s in signals
                ]
                ui.table(
                    columns=[
                        {"name": "time", "label": "UTC Time", "field": "time"},
                        {"name": "symbol", "label": "Symbol", "field": "symbol"},
                        {"name": "market", "label": "Market", "field": "market"},
                        {"name": "action", "label": "Action", "field": "action"},
                        {"name": "price", "label": "Entry", "field": "price"},
                        {"name": "conf", "label": "Conf", "field": "conf"},
                        {"name": "status", "label": "Status", "field": "status"},
                    ],
                    rows=sig_rows,
                ).classes("w-full")
