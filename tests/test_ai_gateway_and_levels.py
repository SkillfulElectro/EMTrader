"""Tests for Multi-Provider AI Gateway, LCD JSON Schema, AI Authority Levels 0-5, and FinMem."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from core.ai.gateway import AIGateway, build_lcd_json_schema, build_provider_request
from core.ai.memory import FinMemStore
from core.ai.mutation_ledger import MutationLedger, MutationValidationError
from core.ai.supervisor import AISupervisor, StructuredReviewOutput
from core.config_schema import AIAuthorityLevel, AIProviderProfile, HardSafetyConfig, StrategyConfig
from core.database import Database
from core.models.signal import MarketType, SignalAction, SignalSizing, UnifiedSignal
from core.risk.firewall import HardRiskFirewall, PortfolioRiskState


def test_lcd_schema_and_provider_request_rules() -> None:
    schema = build_lcd_json_schema(StructuredReviewOutput)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())
    # Must strip numeric bounds from wire schema
    assert "minimum" not in json.dumps(schema)
    assert "maximum" not in json.dumps(schema)

    # Anthropic 2026-10-21 must NOT send temperature and must send strictly ONE auth header
    anth = AIProviderProfile(
        profile_id="anth",
        name="Claude",
        protocol="anthropic_compat",
        base_url="https://api.anthropic.com",
        model="claude-sonnet",
        auth_header_mode="x_api_key",
        anthropic_version="2026-10-21",
        strict_json_schema=True,
    )
    url, headers, body, mode = build_provider_request(anth, "secret-tok", "sys", "usr", "rev", schema, temperature=0.3)
    assert url.endswith("/v1/messages")
    assert "x-api-key" in headers and "Authorization" not in headers
    assert "temperature" not in body
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert mode == "json_schema"

    # Gemini compat uses x-goog-api-key and responseJsonSchema
    gem = AIProviderProfile(
        profile_id="gem",
        name="Gemini",
        protocol="gemini_compat",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        strict_json_schema=True,
    )
    g_url, g_headers, g_body, _ = build_provider_request(gem, "gem-tok", "sys", "usr", "rev", schema)
    assert ":generateContent" in g_url
    assert g_headers["x-goog-api-key"] == "gem-tok"
    assert g_body["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in g_body["generationConfig"]


@pytest.mark.asyncio
async def test_ai_levels_0_through_5_and_mutation_ledger(tmp_path: Path) -> None:
    db = Database(tmp_path / "ai_test.db")
    await db.connect()
    try:
        memory = FinMemStore(db)
        ledger = MutationLedger(db)

        # Seed FinMem with regime memories
        await memory.add_memory("Momentum worked well in calm_trend", regime_state="calm_trend", symbol="BTC/USDT", importance=0.9)
        await memory.add_memory("Tight stops failed in high_vol_stress", regime_state="high_vol_stress", symbol="BTC/USDT", importance=0.8)
        mems = await memory.retrieve_relevant("calm_trend", symbol="BTC/USDT", top_k=2)
        assert mems[0].regime_state == "calm_trend"

        # Mock OpenAI-compatible gateway returning a veto decision
        def veto_handler(request: httpx.Request) -> httpx.Response:
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "veto",
                                    "win_probability": 0.35,
                                    "size_multiplier": 0.5,
                                    "analyst_summary": "Weak breakout",
                                    "bull_case": "Momentum positive",
                                    "bear_case": "Resistance overhead",
                                    "risk_review": "Veto due to low edge",
                                }
                            )
                        }
                    }
                ]
            }
            return httpx.Response(200, json=payload)

        gw = AIGateway(transport=httpx.MockTransport(veto_handler))
        sup = AISupervisor(gateway=gw, memory=memory, ledger=ledger)
        prof = AIProviderProfile(profile_id="p1", name="MockGPT", protocol="openai_compat", model="mock-gpt")

        sig = UnifiedSignal(
            symbol="BTC/USDT",
            market_type=MarketType.SPOT,
            action=SignalAction.BUY_SPOT,
            entry_price=95_000.0,
            sizing=SignalSizing(computed_notional=1_000.0, computed_quantity=0.01),
        )

        # Level 0: Off -> approved without calling AI
        r0 = await sup.supervise_signal(sig, ai_level=AIAuthorityLevel.OFF, profile=prof)
        assert r0.approved is True and r0.vetoed is False

        # Level 1: Advisory -> attaches notes, CANNOT veto
        r1 = await sup.supervise_signal(sig, ai_level=AIAuthorityLevel.ADVISORY, profile=prof)
        assert r1.approved is True and r1.vetoed is False and r1.advisory_only is True
        assert r1.signal.context.bull_case == "Momentum positive"

        # Level 2: Signal Supervisor -> CAN veto
        r2 = await sup.supervise_signal(sig, ai_level=AIAuthorityLevel.SIGNAL_SUPERVISOR, profile=prof)
        assert r2.approved is False and r2.vetoed is True

        # Level 2 cannot propose mutations
        strat = StrategyConfig()
        with pytest.raises(MutationValidationError):
            await sup.propose_config_edit(strat, "defaults.quant.kelly_fraction", 0.30, "test", "calm_trend", "mock-gpt", ai_level=2)

        # Level 3: Bounded Self-Tuner enforces bounds and delta_pct, queues in shadow_eval
        with pytest.raises(MutationValidationError):
            await sup.propose_config_edit(strat, "defaults.quant.kelly_fraction", 0.99, "too big", "calm_trend", "mock-gpt", ai_level=3)

        rec3, strat3 = await sup.propose_config_edit(
            strat, "defaults.quant.kelly_fraction", 0.28, "small bump", "calm_trend", "mock-gpt", ai_level=3
        )
        assert rec3["status"] == "shadow_eval"
        assert strat3.defaults.quant.kelly_fraction == 0.25  # not promoted yet at Level 3

        # Level 5: Full Control edits freely and promotes immediately
        rec5, strat5 = await sup.propose_config_edit(
            strat, "defaults.quant.kelly_fraction", 0.45, "full control", "calm_trend", "mock-gpt", ai_level=5
        )
        assert rec5["status"] == "promoted"
        assert strat5.defaults.quant.kelly_fraction == 0.45

        # Firewall under Level 5: respects toggle, EXCEPT Kill Switch is ALWAYS active
        safety = HardSafetyConfig(max_leverage=5.0, keep_firewall_under_full_control=False, emergency_kill_switch=False)
        fw = HardRiskFirewall(safety)
        state = PortfolioRiskState(equity=10_000.0, daily_pnl_pct=-10.0)
        dec_bypass = fw.evaluate(sig, state, ai_level=5)
        assert dec_bypass.allowed is True and dec_bypass.bypassed_under_full_control is True

        safety.emergency_kill_switch = True
        dec_kill = fw.evaluate(sig, state, ai_level=5)
        assert dec_kill.allowed is False and "EMERGENCY_KILL_SWITCH_ACTIVE" in dec_kill.reasons
    finally:
        await db.close()
