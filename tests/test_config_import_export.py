"""Tests for 3-tier StrategyConfig, secret-stripping Export, and safe Import clamping."""

from __future__ import annotations

import copy
import pytest

from core.config_schema import (
    HardSafetyConfig,
    StrategyConfig,
    apply_profile_mapping,
    export_strategy_bundle,
    preview_and_validate_import,
)


def test_three_tier_inheritance() -> None:
    cfg = StrategyConfig()
    btc = cfg.resolve_symbol("BTC/USDT")
    assert btc.correlation_group == "btc_beta"
    assert btc.execution.maker_fee_bps == 10.0

    btc_irt = cfg.resolve_symbol("BTCIRT")
    assert btc_irt.correlation_group == "nobitex_irt"
    assert btc_irt.execution.maker_fee_bps == 20.0
    assert btc_irt.execution.default_market_type == "spot"


def test_export_strips_secrets_and_validates_sha256() -> None:
    cfg = StrategyConfig()
    # Inject a forbidden-looking key into symbol overrides to test deep sanitization
    cfg.symbols["BTC/USDT"]["api_key"] = "SHOULD_NEVER_EXPORT"
    cfg.symbols["BTC/USDT"]["bot_token"] = "SECRET_TG_TOKEN"

    bundle = export_strategy_bundle(cfg)
    assert "sha256" in bundle
    assert "schema_version" in bundle
    dumped = str(bundle)
    assert "SHOULD_NEVER_EXPORT" not in dumped
    assert "SECRET_TG_TOKEN" not in dumped
    assert "api_key" not in bundle["strategy"]["symbols"]["BTC/USDT"]

    # Tampering with bundle triggers SHA-256 mismatch
    tampered = copy.deepcopy(bundle)
    tampered["strategy"]["name"] = "Tampered Strategy"
    with pytest.raises(ValueError, match="SHA-256"):
        preview_and_validate_import(
            raw_bundle=tampered,
            current_strategy=StrategyConfig(),
            local_safety=HardSafetyConfig(),
            local_profile_ids=set(),
        )


def test_import_clamps_risk_and_forces_shadow_mode() -> None:
    incoming_cfg = StrategyConfig(name="Aggressive Imported")
    incoming_cfg.defaults.execution.default_leverage = 25.0
    incoming_cfg.defaults.execution.risk_per_trade_pct = 10.0
    incoming_cfg.ai_profile_refs["signal_supervisor"] = "foreign_claude_profile"

    bundle = export_strategy_bundle(incoming_cfg)
    safety = HardSafetyConfig(max_leverage=5.0, max_risk_per_trade_pct=2.0, force_shadow_on_import=True)

    preview = preview_and_validate_import(
        raw_bundle=bundle,
        current_strategy=StrategyConfig(),
        local_safety=safety,
        local_profile_ids={"local_gpt"},
    )
    cand = preview["strategy"]
    assert cand.defaults.execution.default_leverage == 5.0
    assert cand.defaults.execution.risk_per_trade_pct == 2.0
    assert len(preview["clamped_notes"]) >= 2
    assert "foreign_claude_profile" in preview["unknown_profiles"]
    assert preview["forced_execution_mode"] == "shadow"
    assert len(preview["diffs"]) > 0

    mapped = apply_profile_mapping(cand, {"foreign_claude_profile": "local_gpt"})
    assert mapped.ai_profile_refs["signal_supervisor"] == "local_gpt"
