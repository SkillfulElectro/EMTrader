"""AI Learning & Immutable Mutation Ledger page (/learning)."""

from __future__ import annotations

from nicegui import ui

from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/learning")
    async def learning_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("AI Learning & Mutation Ledger", "/learning")

        mutations = await engine.ledger.list_mutations(limit=50)
        memories = await engine.memory.retrieve_relevant("calm_trend", top_k=10)

        with ui.column().classes("w-full p-6 gap-6"):
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Immutable Mutation Ledger (Shadow A/B & Deflated Sharpe Ratio)").classes("text-lg font-bold")
                if not mutations:
                    ui.label("No AI strategy mutations recorded yet.").classes("text-sm text-slate-400")
                for m in mutations:
                    with ui.card().classes("w-full p-3 bg-slate-900/60 gap-1"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(
                                f"{m['mutation_id']} | {m['path']}: {m['old_value_json']} -> {m['new_value_json']}"
                            ).classes("font-semibold text-sm")
                            ui.badge(str(m["status"]).upper(), color="teal" if m["status"] == "promoted" else "amber")
                        ui.label(
                            f"Model: {m['ai_model']} (L{m['ai_power_level']}) | Regime: {m['regime_state']} | "
                            f"DSR: {m['dsr_score'] if m['dsr_score'] is not None else 'N/A'} | "
                            f"Shadow Sharpe: {m['shadow_sharpe'] if m['shadow_sharpe'] is not None else 'N/A'} vs "
                            f"Control: {m['control_sharpe'] if m['control_sharpe'] is not None else 'N/A'}"
                        ).classes("text-xs text-slate-400")
                        ui.label(f"Rationale: {m['rationale']}").classes("text-xs")
                        with ui.row().classes("gap-2 mt-1"):
                            async def _promote(mid: str = m["mutation_id"]) -> None:
                                engine.strategy = await engine.ledger.promote_mutation(mid, engine.strategy)
                                engine.save_all_configs()
                                ui.notify(f"Promoted mutation {mid}.", type="positive")
                                ui.navigate.to("/learning")

                            async def _revert(mid: str = m["mutation_id"]) -> None:
                                engine.strategy = await engine.ledger.revert_mutation(mid, engine.strategy)
                                engine.save_all_configs()
                                ui.notify(f"Reverted mutation {mid}.", type="warning")
                                ui.navigate.to("/learning")

                            ui.button("Promote", icon="publish", on_click=_promote).props("color=positive dense")
                            ui.button("Revert", icon="undo", on_click=_revert).props("color=amber flat dense")

            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("FinMem Layered AI Memory").classes("text-lg font-bold")
                if not memories:
                    ui.label("No FinMem reflections recorded yet.").classes("text-sm text-slate-400")
                else:
                    ui.table(
                        columns=[
                            {"name": "layer", "label": "Layer", "field": "layer"},
                            {"name": "regime", "label": "Regime", "field": "regime"},
                            {"name": "symbol", "label": "Symbol", "field": "symbol"},
                            {"name": "score", "label": "Score", "field": "score"},
                            {"name": "summary", "label": "Summary", "field": "summary"},
                        ],
                        rows=[
                            {
                                "layer": mem.layer,
                                "regime": mem.regime_state,
                                "symbol": mem.symbol or "-",
                                "score": f"{mem.score:.2f}",
                                "summary": mem.summary,
                            }
                            for mem in memories
                        ],
                    ).classes("w-full")
