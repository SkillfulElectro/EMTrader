"""Overview & Paper/Live Trading Dashboard (/)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from nicegui import ui

from web.app import render_shell, require_unlocked_or_redirect


def _make_sample_ohlcv(bars: int = 80, start_price: float = 95_000.0) -> pd.DataFrame:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    times = [now - timedelta(minutes=15 * (bars - i)) for i in range(bars)]
    rng = np.random.default_rng(int(now.timestamp()) % 10_000)
    rets = rng.normal(0.0012, 0.004, size=bars)
    closes = start_price * np.exp(np.cumsum(rets))
    opens = np.concatenate([[start_price], closes[:-1]])
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.001, 0.001, size=bars)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.001, 0.001, size=bars)))
    vols = rng.uniform(5.0, 50.0, size=bars)
    return pd.DataFrame(
        {"open_time": times, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}
    )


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
                    ui.label("Execution Mode").classes("text-xs text-slate-400")
                    ui.label(engine.settings.execution_mode.upper()).classes("text-2xl font-bold text-sky-400")
                with ui.card().classes("flex-1 min-w-[200px] p-4"):
                    ui.label("Engine Status").classes("text-xs text-slate-400")
                    status_txt = "ACTIVE" if engine.is_trading_active else "PAUSED"
                    ui.label(status_txt).classes(
                        f"text-2xl font-bold {'text-emerald-400' if engine.is_trading_active else 'text-rose-400'}"
                    )

            # Action bar
            with ui.row().classes("w-full items-center gap-3"):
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

                async def _run_demo_cycle() -> None:
                    df = _make_sample_ohlcv()
                    res = await engine.evaluate_and_execute_symbol("BTC/USDT", df)
                    sig = res.get("signal")
                    msg = f"Cycle done: {sig.action.value if sig else 'N/A'} ({res.get('reason', 'OK')})"
                    ui.notify(msg, type="positive" if res.get("executed") else "info")
                    ui.navigate.to("/")

                ui.button("Run Paper Quant Cycle (BTC/USDT)", icon="play_arrow", on_click=_run_demo_cycle).props("color=teal dense")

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
