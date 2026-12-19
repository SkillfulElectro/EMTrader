"""AI Providers & Authority Control page (/ai)."""

from __future__ import annotations

from nicegui import ui

from core.config_schema import AI_LEVEL_META, AIProviderProfile
from web.app import render_shell, require_unlocked_or_redirect


def register_pages() -> None:
    @ui.page("/ai")
    async def ai_settings_page() -> None:
        if not require_unlocked_or_redirect():
            return
        engine = render_shell("AI Providers & Authority", "/ai")

        with ui.column().classes("w-full p-6 gap-6"):
            # Section 1: AI Authority Level (0-5 including Full Control)
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("AI Authority Control (Levels 0–5)").classes("text-lg font-bold")
                options = {lvl: f"Level {lvl} — {meta['name']}" for lvl, meta in AI_LEVEL_META.items()}
                level_sel = ui.select(options, value=engine.settings.ai_authority_level, label="Authority Level").classes("w-full max-w-lg")
                desc_label = ui.label(AI_LEVEL_META[engine.settings.ai_authority_level]["summary"]).classes("text-sm text-slate-400")

                fw_toggle = ui.switch(
                    "Keep Local Hard Risk Firewall active under Full Control (Recommended)",
                    value=engine.safety.keep_firewall_under_full_control,
                )

                def _on_lvl_change() -> None:
                    desc_label.set_text(AI_LEVEL_META[int(level_sel.value)]["summary"])

                level_sel.on_value_change(lambda _: _on_lvl_change())

                # Explicit confirmation modal for Level 5 Full Control
                with ui.dialog() as fc_dialog, ui.card().classes("p-5 max-w-md gap-3"):
                    ui.label("Confirm Full Control (Level 5)").classes("text-lg font-bold text-rose-400")
                    ui.label(
                        "Level 5 grants the AI autonomous control to open/close Spot, Margin, and Futures trades, "
                        "change symbols/timeframes, and promote strategy edits immediately without manual approval. "
                        "Every action remains logged and the Emergency Kill Switch stays available at all times."
                    ).classes("text-sm")

                    def _confirm_fc() -> None:
                        engine.settings.ai_authority_level = 5
                        engine.safety.keep_firewall_under_full_control = bool(fw_toggle.value)
                        engine.save_all_configs()
                        fc_dialog.close()
                        ui.notify("AI Level 5 (Full Control) enabled.", type="warning")
                        ui.navigate.to("/ai")

                    with ui.row().classes("justify-end gap-2 w-full"):
                        ui.button("Cancel", on_click=fc_dialog.close).props("flat")
                        ui.button("Enable Full Control", on_click=_confirm_fc).props("color=red")

                def _save_authority() -> None:
                    chosen = int(level_sel.value)
                    if chosen == 5 and engine.settings.ai_authority_level != 5:
                        fc_dialog.open()
                        return
                    engine.settings.ai_authority_level = chosen
                    engine.safety.keep_firewall_under_full_control = bool(fw_toggle.value)
                    engine.save_all_configs()
                    ui.notify(f"AI Authority updated to Level {chosen}.", type="positive")
                    ui.navigate.to("/ai")

                ui.button("Save Authority Settings", icon="save", on_click=_save_authority).props("color=primary")

            # Section 2: Add / Edit Model Profile
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Add / Update AI Model Profile").classes("text-lg font-bold")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    pid_in = ui.input("Profile ID", placeholder="openai_main").classes("w-48")
                    name_in = ui.input("Display Name", placeholder="OpenAI GPT-4o").classes("w-56")
                    proto_in = ui.select(
                        ["openai_compat", "anthropic_compat", "gemini_compat"],
                        value="openai_compat",
                        label="Protocol",
                    ).classes("w-48")
                    model_in = ui.input("Model Name", value="gpt-4o-mini").classes("w-56")
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    url_in = ui.input("Base URL", value="https://api.openai.com/v1").classes("flex-1 min-w-[260px]")
                    auth_in = ui.select(
                        ["bearer", "x_api_key", "x_goog_api_key"],
                        value="bearer",
                        label="Auth Header Mode",
                    ).classes("w-48")
                    ver_in = ui.input("Anthropic Version", value="2026-10-21").classes("w-40")
                    token_in = ui.input("API Token (stored in vault)", password=True, password_toggle_button=True).classes("w-64")
                strict_sw = ui.switch("Strict JSON Schema (disable for json_object fallback)", value=True)

                def _save_profile() -> None:
                    pid = (pid_in.value or "").strip()
                    if not pid:
                        ui.notify("Profile ID is required.", type="negative")
                        return
                    sec_key = f"ai_profile_{pid}_token"
                    if token_in.value:
                        engine.vault.set_secret(sec_key, token_in.value.strip())
                    engine.settings.ai_profiles[pid] = AIProviderProfile(
                        profile_id=pid,
                        name=(name_in.value or pid).strip(),
                        protocol=proto_in.value,
                        base_url=(url_in.value or "").strip(),
                        model=(model_in.value or "").strip(),
                        auth_header_mode=auth_in.value,
                        anthropic_version=(ver_in.value or "2026-10-21").strip(),
                        strict_json_schema=bool(strict_sw.value),
                        secret_key=sec_key,
                    )
                    engine.save_all_configs()
                    ui.notify(f"Saved AI profile '{pid}'.", type="positive")
                    ui.navigate.to("/ai")

                ui.button("Save Model Profile", icon="add_circle", on_click=_save_profile).props("color=primary")

            # Section 3: Existing Profiles & Test Connection
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Configured Model Profiles").classes("text-lg font-bold")
                if not engine.settings.ai_profiles:
                    ui.label("No AI model profiles configured yet.").classes("text-sm text-slate-400")
                for pid, prof in list(engine.settings.ai_profiles.items()):
                    hint = engine.vault.get_masked_hint(prof.secret_key) or "(no token)"
                    with ui.row().classes("w-full items-center justify-between border-b border-slate-800 py-2"):
                        ui.label(
                            f"{prof.name} [{pid}] — {prof.protocol} | {prof.model} | {prof.base_url} | Key: {hint}"
                        ).classes("text-sm")
                        with ui.row().classes("gap-2"):
                            async def _test_prof(p: AIProviderProfile = prof) -> None:
                                res = await engine.gateway.test_connection(p)
                                if res.ok:
                                    ui.notify(f"{p.profile_id} OK ({res.latency_ms:.0f} ms, {res.schema_mode})", type="positive")
                                else:
                                    ui.notify(f"{p.profile_id} FAILED: {res.error}", type="negative")

                            def _del_prof(p_id: str = pid) -> None:
                                engine.settings.ai_profiles.pop(p_id, None)
                                engine.save_all_configs()
                                ui.navigate.to("/ai")

                            ui.button("Test Connection", icon="wifi_tethering", on_click=_test_prof).props("color=teal dense")
                            ui.button("Delete", icon="delete", on_click=_del_prof).props("color=red flat dense")

            # Section 4: Role Assignments
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("AI Role Assignments").classes("text-lg font-bold")
                prof_choices = [""] + sorted(engine.settings.ai_profiles.keys())
                role_selects = {}
                with ui.row().classes("w-full gap-3 flex-wrap"):
                    for role in ("signal_supervisor", "config_tuner", "market_analyst", "fallback_profile"):
                        cur_val = engine.settings.ai_role_assignments.get(role, "")
                        if cur_val not in prof_choices:
                            cur_val = ""
                        role_selects[role] = ui.select(prof_choices, value=cur_val, label=role).classes("w-56")

                def _save_roles() -> None:
                    for role, sel in role_selects.items():
                        engine.settings.ai_role_assignments[role] = sel.value or ""
                    engine.save_all_configs()
                    ui.notify("AI role assignments saved.", type="positive")

                ui.button("Save Role Assignments", icon="save", on_click=_save_roles).props("color=primary")
