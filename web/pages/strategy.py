"""Strategy, API Trading Pairs & Multi-Timeframe Editor + Safe Export/Import (/strategy)."""

from __future__ import annotations

import json

from nicegui import ui

from core.config_schema import (
    TradingPairSelection,
    apply_profile_mapping,
    export_strategy_bundle,
    preview_and_validate_import,
)
from core.data.mtf_router import TIMEFRAME_SECONDS
from core.execution.base import MarketPairInfo
from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/strategy")
    async def strategy_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("Strategy, Pairs & MTF Editor", "/strategy")
        s = engine.strategy
        d = s.defaults
        active_tf = engine.settings.active_timeframes

        with ui.column().classes("w-full p-6 gap-6"):
            # Section 1: Active Trading Pairs (Fetched from Exchange API) & Timeframes
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Active Trading Pairs (From Exchange API) & Timeframes").classes("text-lg font-bold")
                ui.label(
                    "EMTrader operates strictly on pairs fetched from your connected exchange API and selected below "
                    "(never hardcoded default pairs). Configure global or per-pair Regime, Setup, and Entry timeframes."
                ).classes("text-xs text-slate-400")

                sources = dict(engine.list_exchange_sources())
                default_source = next(iter(sources.keys()))
                fetched_pairs: dict[str, MarketPairInfo] = {}
                supported_tfs: list[str] = list(TIMEFRAME_SECONDS.keys())

                with ui.row().classes("w-full gap-3 flex-wrap items-center"):
                    src_sel = ui.select(sources, value=default_source, label="Exchange API Source").classes("w-64")
                    pair_sel = ui.select(
                        options={},
                        label="Select Pair from API",
                        with_input=True,
                    ).classes("flex-1 min-w-[260px]")
                    pair_mkt_sel = ui.select(
                        ["spot", "margin", "futures_perp"],
                        value="spot",
                        label="Market Type",
                    ).classes("w-40")

                with ui.row().classes("w-full gap-3 flex-wrap items-center"):
                    tf_override_opts = {"": "(Use Global Active TF)"} | {tf: tf for tf in supported_tfs}
                    pair_reg_tf = ui.select(tf_override_opts, value="", label="Pair Regime TF (optional)").classes("w-52")
                    pair_set_tf = ui.select(tf_override_opts, value="", label="Pair Setup TF (optional)").classes("w-52")
                    pair_ent_tf = ui.select(tf_override_opts, value="", label="Pair Entry TF (optional)").classes("w-52")

                fetch_status_lbl = ui.label("Click 'Fetch Pairs & Timeframes from API' to load live markets.").classes("text-xs text-sky-300")

                def _on_pair_selected() -> None:
                    sym = pair_sel.value
                    info = fetched_pairs.get(sym) if sym else None
                    if info is not None:
                        pair_mkt_sel.set_value(info.market_type)

                pair_sel.on_value_change(lambda _: _on_pair_selected())

                async def _fetch_api_pairs() -> None:
                    src = src_sel.value or default_source
                    try:
                        pairs, tfs = await engine.fetch_exchange_pairs(src)
                    except Exception as exc:
                        ui.notify(f"Failed to fetch pairs from {src}: {exc}", type="negative")
                        return
                    fetched_pairs.clear()
                    opts: dict[str, str] = {}
                    for item in pairs:
                        fetched_pairs[item.symbol] = item
                        price_txt = f" | last: {item.last_price:,.6g}" if item.last_price is not None else ""
                        opts[item.symbol] = f"{item.symbol} [{item.market_type}]{price_txt}"
                    pair_sel.set_options(opts)
                    if opts:
                        first_sym = next(iter(opts))
                        pair_sel.set_value(first_sym)
                        _on_pair_selected()

                    if tfs:
                        supported_tfs[:] = list(tfs)
                        new_tf_opts = {"": "(Use Global Active TF)"} | {tf: tf for tf in supported_tfs}
                        pair_reg_tf.set_options(new_tf_opts)
                        pair_set_tf.set_options(new_tf_opts)
                        pair_ent_tf.set_options(new_tf_opts)
                        tf_reg.set_options(supported_tfs)
                        tf_set.set_options(supported_tfs)
                        tf_ent.set_options(supported_tfs)

                    fetch_status_lbl.set_text(
                        f"Loaded {len(pairs)} live pairs and {len(tfs)} timeframes ({', '.join(tfs)}) from {src}."
                    )
                    ui.notify(f"Fetched {len(pairs)} pairs from {src}.", type="positive")

                def _add_api_pair() -> None:
                    sym = (pair_sel.value or "").strip()
                    if not sym or sym not in fetched_pairs:
                        ui.notify("Fetch pairs from the exchange API and select a pair first.", type="warning")
                        return
                    src = src_sel.value or default_source
                    info = fetched_pairs[sym]
                    asset_cls = "nobitex_irt" if info.quote == "IRT" else "crypto"

                    new_entry = TradingPairSelection(
                        symbol=sym,
                        source=src,
                        market_type=pair_mkt_sel.value or info.market_type,
                        enabled=True,
                        regime_tf=(pair_reg_tf.value or "").strip(),
                        setup_tf=(pair_set_tf.value or "").strip(),
                        entry_tf=(pair_ent_tf.value or "").strip(),
                        asset_class=asset_cls,
                        from_api=True,
                    )
                    # Replace existing entry for same (symbol, source) or append
                    replaced = False
                    for idx, cur in enumerate(engine.settings.active_pairs):
                        if cur.symbol == sym and cur.source == src:
                            engine.settings.active_pairs[idx] = new_entry
                            replaced = True
                            break
                    if not replaced:
                        engine.settings.active_pairs.append(new_entry)

                    if sym not in engine.strategy.symbols:
                        engine.strategy.symbols[sym] = {
                            "asset_class": asset_cls,
                            "correlation_group": asset_cls,
                        }
                    engine.save_all_configs()
                    ui.notify(f"{'Updated' if replaced else 'Added'} API pair {sym} ({src}).", type="positive")
                    ui.navigate.to("/strategy")

                with ui.row().classes("gap-3 flex-wrap"):
                    ui.button("Fetch Pairs & Timeframes from API", icon="cloud_download", on_click=_fetch_api_pairs).props("color=teal")
                    ui.button("Add Selected API Pair", icon="add_circle", on_click=_add_api_pair).props("color=primary")

                # Configured Active Pairs list
                ui.label("Selected Active Pairs").classes("text-sm font-semibold mt-2")
                if not engine.settings.active_pairs:
                    ui.label(
                        "No active API pairs configured yet. Fetch pairs from Nobitex or a CCXT exchange above to set what EMTrader runs on."
                    ).classes("text-sm text-amber-400")
                else:
                    for idx, pair in enumerate(list(engine.settings.active_pairs)):
                        eff_tf = engine.resolve_pair_timeframes(pair)
                        with ui.row().classes("w-full items-center justify-between border-b border-slate-800 py-2 flex-wrap gap-2"):
                            ui.label(
                                f"{pair.symbol} [{pair.source} | {pair.market_type}] — "
                                f"TFs: Regime={eff_tf.regime}, Setup={eff_tf.setup}, Entry={eff_tf.entry}"
                            ).classes("text-sm")
                            with ui.row().classes("items-center gap-2"):
                                def _toggle_pair(val: bool, i: int = idx) -> None:
                                    engine.settings.active_pairs[i].enabled = bool(val)
                                    engine.save_all_configs()

                                def _remove_pair(i: int = idx) -> None:
                                    removed = engine.settings.active_pairs.pop(i)
                                    engine.save_all_configs()
                                    ui.notify(f"Removed {removed.symbol} from active pairs.", type="warning")
                                    ui.navigate.to("/strategy")

                                ui.switch("Active", value=pair.enabled, on_change=lambda e, i=idx: _toggle_pair(e.value, i))
                                ui.button("Remove", icon="delete", on_click=_remove_pair).props("color=red flat dense")

            # Section 2: Global Active Timeframes & Quant Research Parameters
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Global Active Timeframes & Quant Research Parameters").classes("text-lg font-bold")
                tf_choices = sorted(
                    set(supported_tfs) | {active_tf.regime, active_tf.setup, active_tf.entry, d.timeframes.regime, d.timeframes.setup, d.timeframes.entry},
                    key=lambda x: TIMEFRAME_SECONDS.get(x, 999999),
                )
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    tf_reg = ui.select(tf_choices, value=active_tf.regime or d.timeframes.regime, label="Regime TF").classes("w-36")
                    tf_set = ui.select(tf_choices, value=active_tf.setup or d.timeframes.setup, label="Setup TF").classes("w-36")
                    tf_ent = ui.select(tf_choices, value=active_tf.entry or d.timeframes.entry, label="Entry TF").classes("w-36")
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
                    reg_val = (tf_reg.value or "4h").strip()
                    set_val = (tf_set.value or "1h").strip()
                    ent_val = (tf_ent.value or "15m").strip()
                    d.timeframes.regime = reg_val
                    d.timeframes.setup = set_val
                    d.timeframes.entry = ent_val
                    engine.settings.active_timeframes.regime = reg_val
                    engine.settings.active_timeframes.setup = set_val
                    engine.settings.active_timeframes.entry = ent_val
                    d.execution.default_market_type = mkt_type.value
                    d.execution.default_leverage = float(lev_in.value or 1.0)
                    d.quant.vol_target_annual = float(vol_in.value or 0.20)
                    d.quant.kelly_fraction = float(kelly_in.value or 0.25)
                    d.quant.dsr_threshold = float(dsr_in.value or 0.95)
                    d.quant.triple_barrier_pt_mult = float(pt_in.value or 2.0)
                    d.quant.triple_barrier_sl_mult = float(sl_in.value or 1.0)
                    d.quant.hrp_enabled = bool(hrp_sw.value)
                    engine.save_all_configs()
                    ui.notify("Global timeframes and strategy defaults saved.", type="positive")
                    ui.navigate.to("/strategy")

                ui.button("Save Timeframes & Strategy Defaults", icon="save", on_click=_save_defaults).props("color=primary")

            # Section 3: Export & Import with Visual Diff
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
