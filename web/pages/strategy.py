"""Strategy & Multi-Timeframe Editor + Safe Export/Import with Diff Preview (/strategy)."""

from __future__ import annotations

import json

from nicegui import ui

from core.config_schema import (
    apply_profile_mapping,
    export_strategy_bundle,
    preview_and_validate_import,
)
from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/strategy")
    async def strategy_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("Strategy & Multi-Timeframe Editor", "/strategy")
        s = engine.strategy
        d = s.defaults

        with ui.column().classes("w-full p-6 gap-6"):
            # Core Defaults & Quant Parameters
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Default Tier — Timeframes & Quant Research Parameters").classes("text-lg font-bold")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    tf_reg = ui.input("Regime TF", value=d.timeframes.regime).classes("w-32")
                    tf_set = ui.input("Setup TF", value=d.timeframes.setup).classes("w-32")
                    tf_ent = ui.input("Entry TF", value=d.timeframes.entry).classes("w-32")
                    mkt_type = ui.select(["spot", "futures_perp", "margin"], value=d.execution.default_market_type, label="Default Market").classes("w-44")
                    lev_in = ui.number("Default Leverage", value=d.execution.default_leverage, min=1.0, max=50.0, step=0.5).classes("w-40")

                with ui.row().classes("w-full gap-3 flex-wrap"):
                    vol_in = ui.number("Vol Target (Annual)", value=d.quant.vol_target_annual, min=0.02, max=2.0, step=0.02).classes("w-44")
                    kelly_in = ui.number("Fractional Kelly", value=d.quant.kelly_fraction, min=0.05, max=1.0, step=0.05).classes("w-44")
                    dsr_in = ui.number("DSR Gate Threshold", value=d.quant.dsr_threshold, min=0.5, max=0.999, step=0.01).classes("w-44")
                    pt_in = ui.number("Triple-Barrier PT Mult", value=d.quant.triple_barrier_pt_mult, min=0.5, max=10.0, step=0.25).classes("w-48")
                    sl_in = ui.number("Triple-Barrier SL Mult", value=d.quant.triple_barrier_sl_mult, min=0.25, max=5.0, step=0.25).classes("w-48")
                    hrp_sw = ui.switch("Enable HRP Allocation", value=d.quant.hrp_enabled)

                def _save_defaults() -> None:
                    d.timeframes.regime = (tf_reg.value or "4h").strip()
                    d.timeframes.setup = (tf_set.value or "1h").strip()
                    d.timeframes.entry = (tf_ent.value or "15m").strip()
                    d.execution.default_market_type = mkt_type.value
                    d.execution.default_leverage = float(lev_in.value or 1.0)
                    d.quant.vol_target_annual = float(vol_in.value or 0.20)
                    d.quant.kelly_fraction = float(kelly_in.value or 0.25)
                    d.quant.dsr_threshold = float(dsr_in.value or 0.95)
                    d.quant.triple_barrier_pt_mult = float(pt_in.value or 2.0)
                    d.quant.triple_barrier_sl_mult = float(sl_in.value or 1.0)
                    d.quant.hrp_enabled = bool(hrp_sw.value)
                    engine.save_all_configs()
                    ui.notify("Strategy defaults saved.", type="positive")

                ui.button("Save Strategy Defaults", icon="save", on_click=_save_defaults).props("color=primary")

            # Export & Import with Visual Diff
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Safe Strategy Export / Import (Secret-Free JSON)").classes("text-lg font-bold")
                ui.label(
                    "Export strips all API keys, tokens, vault data, and personal hard risk caps. "
                    "Import validates schema + SHA-256, previews diffs, clamps risk hints, and defaults to Shadow Mode."
                ).classes("text-sm text-slate-400")

                export_area = ui.textarea("Exported / Incoming JSON Bundle").classes("w-full font-mono text-xs").props("rows=10")

                def _do_export() -> None:
                    bundle = export_strategy_bundle(engine.strategy)
                    export_area.set_value(json.dumps(bundle, indent=2))
                    ui.download(json.dumps(bundle, indent=2).encode("utf-8"), "emtrader_strategy_export.json")
                    ui.notify("Secret-free strategy bundle exported.", type="positive")

                diff_container = ui.column().classes("w-full gap-2")
                pending_state: dict[str, object] = {}

                def _preview_import() -> None:
                    diff_container.clear()
                    try:
                        raw = json.loads(export_area.value or "{}")
                        preview = preview_and_validate_import(
                            raw_bundle=raw,
                            current_strategy=engine.strategy,
                            local_safety=engine.safety,
                            local_profile_ids=set(engine.settings.ai_profiles.keys()),
                        )
                        pending_state["preview"] = preview
                    except Exception as exc:
                        ui.notify(f"Import validation failed: {exc}", type="negative")
                        return

                    with diff_container:
                        if preview["clamped_notes"]:
                            for note in preview["clamped_notes"]:
                                ui.label(f"Clamped: {note}").classes("text-xs text-amber-400")
                        if preview["unknown_profiles"]:
                            ui.label(
                                f"Unmapped AI profiles: {', '.join(preview['unknown_profiles'])} (will map to blank unless reassigned)."
                            ).classes("text-xs text-sky-400")
                        diffs = preview["diffs"]
                        ui.label(f"Detected {len(diffs)} config differences:").classes("text-sm font-semibold")
                        ui.table(
                            columns=[
                                {"name": "path", "label": "Path", "field": "path"},
                                {"name": "change", "label": "Change", "field": "change"},
                                {"name": "old", "label": "Current", "field": "old"},
                                {"name": "new", "label": "Incoming", "field": "new"},
                            ],
                            rows=[
                                {
                                    "path": item["path"],
                                    "change": item["change"],
                                    "old": str(item["old"]),
                                    "new": str(item["new"]),
                                }
                                for item in diffs[:40]
                            ],
                        ).classes("w-full")

                        def _apply_import() -> None:
                            cand = preview["strategy"]
                            if preview["unknown_profiles"]:
                                cand = apply_profile_mapping(
                                    cand, {u: "" for u in preview["unknown_profiles"]}
                                )
                            engine.strategy = cand
                            if preview["forced_execution_mode"]:
                                engine.settings.execution_mode = preview["forced_execution_mode"]
                            engine.save_all_configs()
                            ui.notify("Strategy imported safely (Shadow Mode active).", type="positive")
                            ui.navigate.to("/strategy")

                        ui.button("Confirm & Apply Imported Strategy", icon="check", on_click=_apply_import).props("color=positive")

                with ui.row().classes("gap-3"):
                    ui.button("Export Secret-Free JSON", icon="download", on_click=_do_export).props("color=teal")
                    ui.button("Preview Import Diff", icon="compare_arrows", on_click=_preview_import).props("color=primary")
