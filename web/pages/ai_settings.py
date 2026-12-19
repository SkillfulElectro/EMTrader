"""AI Providers, Secret Lifecycle & Authority Control page (/ai)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from nicegui import ui

from core.ai.gateway import AI_PROTOCOL_DEFAULTS, ModelInfo
from core.config_schema import (
    AI_LEVEL_META,
    AIProviderProfile,
    sanitize_profile_id,
    sanitize_secret_token,
    validate_env_var_name,
    validate_provider_base_url,
)
from web.app import render_shell, require_unlocked_or_redirect


def _format_model_info_summary(info: dict[str, Any] | ModelInfo | None) -> str:
    if not info:
        return "No API model metadata fetched yet."
    data = info.model_dump() if isinstance(info, ModelInfo) else dict(info)
    parts: list[str] = []
    if data.get("display_name") and data.get("display_name") != data.get("id"):
        parts.append(f"Name: {data['display_name']}")
    if data.get("provider"):
        parts.append(f"Provider: {data['provider']}")
    if data.get("context_window"):
        parts.append(f"Context: {int(data['context_window']):,} tok")
    if data.get("max_output_tokens"):
        parts.append(f"Max Output: {int(data['max_output_tokens']):,} tok")
    if data.get("created"):
        parts.append(f"Created: {data['created']}")
    caps = data.get("capabilities") or []
    if caps:
        parts.append(f"Capabilities: {', '.join(str(c) for c in caps[:6])}")
    if data.get("description"):
        desc = str(data["description"]).strip()
        parts.append(f"Info: {desc[:180]}{'...' if len(desc) > 180 else ''}")
    return " | ".join(parts) if parts else "Metadata fetched (no extended fields reported by API)."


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

            # Section 2: Add / Edit Model Profile with Best-Practice Secrets & API Model Discovery
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Add / Update AI Model Profile & API Discovery").classes("text-lg font-bold")
                ui.label(
                    "Secrets are never written to settings.json: store them in the encrypted local vault "
                    "(Scrypt + Fernet) or reference a host environment variable. HTTPS is enforced for remote endpoints."
                ).classes("text-xs text-slate-400")

                discovered_models: dict[str, ModelInfo] = {}
                selected_model_info: dict[str, Any] = {}
                editing_state: dict[str, str] = {"profile_id": ""}

                with ui.row().classes("w-full gap-3 flex-wrap"):
                    pid_in = ui.input("Profile ID", placeholder="openai_main").classes("w-48")
                    name_in = ui.input("Display Name", placeholder="OpenAI GPT-4o").classes("w-56")
                    proto_in = ui.select(
                        ["openai_compat", "anthropic_compat", "gemini_compat"],
                        value="openai_compat",
                        label="Protocol",
                    ).classes("w-48")
                    auth_in = ui.select(
                        ["bearer", "x_api_key", "x_goog_api_key"],
                        value="bearer",
                        label="Auth Header Mode",
                    ).classes("w-48")

                with ui.row().classes("w-full gap-3 flex-wrap"):
                    url_in = ui.input("Base URL (HTTPS required for remote)", value="https://api.openai.com/v1").classes("flex-1 min-w-[260px]")
                    ver_in = ui.input("Anthropic Version", value="2026-10-21").classes("w-40")
                    ver_in.set_visibility(False)

                # Secret management row (Vault vs Env Var)
                with ui.row().classes("w-full gap-3 flex-wrap items-center"):
                    sec_src_in = ui.select(
                        {"vault": "Encrypted Vault (Recommended)", "env": "Environment Variable"},
                        value="vault",
                        label="Secret Source",
                    ).classes("w-60")
                    token_in = ui.input(
                        "API Secret (stored encrypted in vault; blank keeps existing)",
                        password=True,
                        password_toggle_button=True,
                    ).props('autocomplete="new-password"').classes("flex-1 min-w-[260px]")
                    env_var_in = ui.input(
                        "Environment Variable Name",
                        value="OPENAI_API_KEY",
                        placeholder="OPENAI_API_KEY",
                    ).classes("w-60")
                    env_var_in.set_visibility(False)
                    secret_status_lbl = ui.label("Vault key: new secret required for remote APIs").classes("text-xs text-slate-400")

                # Model Discovery & Selection row
                with ui.row().classes("w-full gap-3 flex-wrap items-center"):
                    model_in = ui.input("Model ID", value="gpt-4o-mini").classes("w-64")
                    api_model_sel = ui.select(
                        options={},
                        label="Models Fetched from API",
                        with_input=True,
                    ).classes("flex-1 min-w-[260px]")
                    api_model_sel.set_visibility(False)

                model_info_lbl = ui.label("Click 'Fetch Models from API' to discover available models and inspect context/capabilities.").classes("text-xs text-sky-300")

                strict_sw = ui.switch("Strict JSON Schema (disable for json_object fallback)", value=True)

                def _refresh_secret_status() -> None:
                    src = sec_src_in.value
                    token_in.set_visibility(src == "vault")
                    env_var_in.set_visibility(src == "env")
                    if src == "env":
                        var_name = (env_var_in.value or "").strip()
                        is_set = bool(var_name and os.environ.get(var_name))
                        secret_status_lbl.set_text(
                            f"Env '{var_name}': {'SET in process environment' if is_set else 'NOT currently set'}"
                        )
                    else:
                        pid_cur = (pid_in.value or "").strip()
                        existing = engine.settings.ai_profiles.get(pid_cur)
                        if existing and existing.secret_key and engine.vault.has_secret(existing.secret_key):
                            hint = engine.vault.get_masked_hint(existing.secret_key)
                            secret_status_lbl.set_text(
                                f"Vault key saved ({hint}) — enter a new key only to rotate."
                            )
                        else:
                            secret_status_lbl.set_text("Vault key: enter API key to encrypt in local vault.")

                def _on_protocol_change() -> None:
                    proto = proto_in.value
                    defaults = AI_PROTOCOL_DEFAULTS.get(proto, {})
                    ver_in.set_visibility(proto == "anthropic_compat")
                    if not editing_state["profile_id"]:
                        if defaults.get("base_url"):
                            url_in.set_value(defaults["base_url"])
                        if defaults.get("auth_header_mode"):
                            auth_in.set_value(defaults["auth_header_mode"])
                        if defaults.get("env_var_hint"):
                            env_var_in.set_value(defaults["env_var_hint"])
                    _refresh_secret_status()

                def _on_api_model_picked() -> None:
                    mid = api_model_sel.value
                    if not mid:
                        return
                    model_in.set_value(mid)
                    info = discovered_models.get(mid)
                    if info is not None:
                        selected_model_info.clear()
                        selected_model_info.update(info.model_dump(exclude={"raw"}))
                        model_info_lbl.set_text(_format_model_info_summary(info))

                proto_in.on_value_change(lambda _: _on_protocol_change())
                sec_src_in.on_value_change(lambda _: _refresh_secret_status())
                env_var_in.on_value_change(lambda _: _refresh_secret_status())
                pid_in.on_value_change(lambda _: _refresh_secret_status())
                api_model_sel.on_value_change(lambda _: _on_api_model_picked())

                def _build_draft_profile() -> tuple[AIProviderProfile, str | None]:
                    pid_raw = (pid_in.value or "draft_profile").strip()
                    base_url = validate_provider_base_url(url_in.value or "")
                    src = sec_src_in.value or "vault"
                    existing = engine.settings.ai_profiles.get(pid_raw)
                    sec_key = existing.secret_key if existing and existing.secret_key else f"ai_profile_{pid_raw}_token"
                    env_var = validate_env_var_name(env_var_in.value or "") if src == "env" else ""
                    explicit_tok = sanitize_secret_token(token_in.value) if (src == "vault" and token_in.value) else None
                    prof = AIProviderProfile(
                        profile_id=pid_raw,
                        name=(name_in.value or pid_raw).strip(),
                        protocol=proto_in.value,
                        base_url=base_url,
                        model=(model_in.value or "").strip(),
                        auth_header_mode=auth_in.value,
                        anthropic_version=(ver_in.value or "2026-10-21").strip(),
                        strict_json_schema=bool(strict_sw.value),
                        secret_key=sec_key if src == "vault" else "",
                        secret_source=src,
                        secret_env_var=env_var,
                    )
                    return prof, explicit_tok

                async def _fetch_models() -> None:
                    try:
                        draft, explicit_tok = _build_draft_profile()
                    except ValueError as exc:
                        ui.notify(str(exc), type="negative")
                        return
                    res = await engine.gateway.list_models(draft, explicit_token=explicit_tok)
                    if not res.ok:
                        ui.notify(f"Model discovery failed: {res.error}", type="negative")
                        return
                    discovered_models.clear()
                    opts: dict[str, str] = {}
                    for m in res.models:
                        discovered_models[m.id] = m
                        ctx_part = f" ({m.context_window:,} ctx)" if m.context_window else ""
                        opts[m.id] = f"{m.id}{ctx_part}"
                    api_model_sel.set_options(opts)
                    api_model_sel.set_visibility(bool(opts))
                    if opts:
                        current_mid = (model_in.value or "").strip()
                        chosen_mid = current_mid if current_mid in opts else next(iter(opts))
                        api_model_sel.set_value(chosen_mid)
                        _on_api_model_picked()
                    ui.notify(f"Fetched {len(res.models)} models from API ({res.latency_ms:.0f} ms).", type="positive")

                async def _fetch_single_model_info() -> None:
                    try:
                        draft, explicit_tok = _build_draft_profile()
                    except ValueError as exc:
                        ui.notify(str(exc), type="negative")
                        return
                    mid = (model_in.value or "").strip()
                    if not mid:
                        ui.notify("Enter or select a Model ID first.", type="warning")
                        return
                    info, err = await engine.gateway.get_model_info(draft, model_id=mid, explicit_token=explicit_tok)
                    if err or info is None:
                        ui.notify(f"Model info lookup failed: {err}", type="negative")
                        return
                    selected_model_info.clear()
                    selected_model_info.update(info.model_dump(exclude={"raw"}))
                    model_info_lbl.set_text(_format_model_info_summary(info))
                    ui.notify(f"Loaded metadata for '{info.id}'.", type="positive")

                def _save_profile() -> None:
                    try:
                        pid = sanitize_profile_id(pid_in.value or "")
                        base_url = validate_provider_base_url(url_in.value or "")
                        src = sec_src_in.value or "vault"
                        env_var = validate_env_var_name(env_var_in.value or "") if src == "env" else ""
                        cleaned_token = sanitize_secret_token(token_in.value) if src == "vault" else ""
                    except ValueError as exc:
                        ui.notify(str(exc), type="negative")
                        return

                    model_val = (model_in.value or "").strip()
                    if not model_val:
                        ui.notify("Model ID is required (fetch from API or enter manually).", type="negative")
                        return

                    existing = engine.settings.ai_profiles.get(pid)
                    sec_key = f"ai_profile_{pid}_token"
                    secret_updated_at = existing.secret_updated_at if existing else ""

                    if src == "vault":
                        if cleaned_token:
                            engine.vault.set_secret(sec_key, cleaned_token)
                            secret_updated_at = datetime.now(timezone.utc).isoformat()
                        elif not engine.vault.has_secret(sec_key) and not base_url.startswith("http://"):
                            ui.notify("An API secret is required for new remote vault profiles.", type="negative")
                            return
                    else:
                        # Switching to env var removes stale vault secret to avoid orphaned credentials
                        if existing and existing.secret_key:
                            engine.vault.delete_secret(existing.secret_key)
                        sec_key = ""

                    cached_info = dict(selected_model_info) if selected_model_info else (
                        dict(existing.model_info) if existing and existing.model == model_val else {}
                    )
                    engine.settings.ai_profiles[pid] = AIProviderProfile(
                        profile_id=pid,
                        name=(name_in.value or pid).strip(),
                        protocol=proto_in.value,
                        base_url=base_url,
                        model=model_val,
                        auth_header_mode=auth_in.value,
                        anthropic_version=(ver_in.value or "2026-10-21").strip(),
                        strict_json_schema=bool(strict_sw.value),
                        secret_key=sec_key,
                        secret_source=src,
                        secret_env_var=env_var,
                        secret_updated_at=secret_updated_at,
                        model_info=cached_info,
                    )
                    token_in.set_value("")
                    engine.save_all_configs()
                    ui.notify(f"Saved AI profile '{pid}' with best-practice secret storage.", type="positive")
                    ui.navigate.to("/ai")

                def _clear_vault_secret() -> None:
                    pid = (pid_in.value or "").strip()
                    prof = engine.settings.ai_profiles.get(pid)
                    if not prof or not prof.secret_key:
                        ui.notify("No saved vault secret for this Profile ID.", type="warning")
                        return
                    engine.vault.delete_secret(prof.secret_key)
                    prof.secret_updated_at = ""
                    engine.save_all_configs()
                    _refresh_secret_status()
                    ui.notify(f"Cleared vault secret for '{pid}'.", type="warning")

                with ui.row().classes("gap-3 flex-wrap"):
                    ui.button("Fetch Models from API", icon="cloud_download", on_click=_fetch_models).props("color=teal")
                    ui.button("Fetch Model Info", icon="info", on_click=_fetch_single_model_info).props("color=sky flat")
                    ui.button("Save Model Profile", icon="add_circle", on_click=_save_profile).props("color=primary")
                    ui.button("Clear Vault Secret", icon="key_off", on_click=_clear_vault_secret).props("color=amber flat")

            # Section 3: Existing Profiles & Test Connection
            with ui.card().classes("w-full p-5 gap-3"):
                ui.label("Configured Model Profiles").classes("text-lg font-bold")
                if not engine.settings.ai_profiles:
                    ui.label("No AI model profiles configured yet.").classes("text-sm text-slate-400")
                for pid, prof in list(engine.settings.ai_profiles.items()):
                    if prof.secret_source == "env":
                        env_ok = bool(prof.secret_env_var and os.environ.get(prof.secret_env_var))
                        sec_badge = f"ENV:{prof.secret_env_var} ({'set' if env_ok else 'missing'})"
                    else:
                        hint = engine.vault.get_masked_hint(prof.secret_key) or "(no token)"
                        rot = f", rotated {prof.secret_updated_at[:10]}" if prof.secret_updated_at else ""
                        sec_badge = f"Vault: {hint}{rot}"
                    with ui.column().classes("w-full border-b border-slate-800 py-2 gap-1"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                            ui.label(
                                f"{prof.name} [{pid}] — {prof.protocol} | {prof.model} | {prof.base_url} | {sec_badge}"
                            ).classes("text-sm font-medium")
                            with ui.row().classes("gap-2"):
                                def _edit_prof(p: AIProviderProfile = prof) -> None:
                                    editing_state["profile_id"] = p.profile_id
                                    pid_in.set_value(p.profile_id)
                                    name_in.set_value(p.name)
                                    proto_in.set_value(p.protocol)
                                    auth_in.set_value(p.auth_header_mode)
                                    url_in.set_value(p.base_url)
                                    ver_in.set_value(p.anthropic_version)
                                    ver_in.set_visibility(p.protocol == "anthropic_compat")
                                    model_in.set_value(p.model)
                                    strict_sw.set_value(p.strict_json_schema)
                                    sec_src_in.set_value(p.secret_source)
                                    env_var_in.set_value(p.secret_env_var)
                                    token_in.set_value("")
                                    selected_model_info.clear()
                                    if p.model_info:
                                        selected_model_info.update(p.model_info)
                                    model_info_lbl.set_text(_format_model_info_summary(p.model_info))
                                    _refresh_secret_status()
                                    ui.notify(f"Loaded '{p.profile_id}' into editor (secret stays hidden in vault).", type="info")

                                async def _refresh_prof_info(p: AIProviderProfile = prof) -> None:
                                    info, err = await engine.gateway.get_model_info(p)
                                    if err or info is None:
                                        ui.notify(f"Info fetch failed for {p.profile_id}: {err}", type="negative")
                                        return
                                    p.model_info = info.model_dump(exclude={"raw"})
                                    engine.save_all_configs()
                                    ui.notify(f"Updated model info for {p.profile_id}.", type="positive")
                                    ui.navigate.to("/ai")

                                async def _test_prof(p: AIProviderProfile = prof) -> None:
                                    res = await engine.gateway.test_connection(p)
                                    if res.ok:
                                        ui.notify(f"{p.profile_id} OK ({res.latency_ms:.0f} ms, {res.schema_mode})", type="positive")
                                    else:
                                        ui.notify(f"{p.profile_id} FAILED: {res.error}", type="negative")

                                def _del_prof(p_id: str = pid) -> None:
                                    engine.delete_ai_profile(p_id)
                                    ui.notify(f"Deleted profile '{p_id}' and purged its vault secret.", type="warning")
                                    ui.navigate.to("/ai")

                                ui.button("Edit", icon="edit", on_click=_edit_prof).props("flat dense")
                                ui.button("Model Info", icon="info", on_click=_refresh_prof_info).props("color=sky flat dense")
                                ui.button("Test", icon="wifi_tethering", on_click=_test_prof).props("color=teal dense")
                                ui.button("Delete", icon="delete", on_click=_del_prof).props("color=red flat dense")
                        if prof.model_info:
                            ui.label(_format_model_info_summary(prof.model_info)).classes("text-xs text-slate-400")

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
