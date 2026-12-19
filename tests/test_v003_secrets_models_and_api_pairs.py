"""Tests for v0.0.3: AI secret best practices, API model list/info discovery, and API pairs & timeframes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from core.ai.gateway import AIGateway, redact_secret
from core.config_schema import (
    AIProviderProfile,
    CCXTAccountConfig,
    LocalSettings,
    NobitexAccountConfig,
    TimeframeConfig,
    TradingPairSelection,
    sanitize_profile_id,
    sanitize_secret_token,
    validate_env_var_name,
    validate_provider_base_url,
)
from core.engine import EMTraderEngine
from core.execution.ccxt_adapter import CCXTAdapter
from core.execution.nobitex import NobitexAdapter
from core.vault import SecretVault


def test_secret_sanitization_and_url_validation() -> None:
    assert sanitize_profile_id("openai_main-1.0") == "openai_main-1.0"
    with pytest.raises(ValueError):
        sanitize_profile_id("bad id with spaces")

    assert sanitize_secret_token("  Bearer sk-test-12345  ") == "sk-test-12345"
    assert sanitize_secret_token("Token my-tok") == "my-tok"
    with pytest.raises(ValueError):
        sanitize_secret_token("sk-bad\nnewline")

    assert validate_env_var_name("OPENAI_API_KEY") == "OPENAI_API_KEY"
    with pytest.raises(ValueError):
        validate_env_var_name("openai_key")

    assert validate_provider_base_url("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert validate_provider_base_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"
    assert validate_provider_base_url("http://localhost:8000/v1") == "http://localhost:8000/v1"
    with pytest.raises(ValueError):
        validate_provider_base_url("http://api.openai.com/v1")

    assert redact_secret("Error with sk-secret-999 leaked", "sk-secret-999") == "Error with [REDACTED] leaked"


@pytest.mark.asyncio
async def test_gateway_list_models_and_model_info_all_protocols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = SecretVault(tmp_path / "vault.enc")
    vault.initialize("strong-pass-123")
    vault.set_secret("ai_profile_oai_token", "sk-oai-secret")
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-env-secret")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/v1/models") and "openai" in url:
            assert request.headers.get("Authorization") == "Bearer sk-oai-secret"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "gpt-4o-mini",
                            "owned_by": "openai",
                            "created": 1721260800,
                            "context_length": 128000,
                            "max_output_tokens": 16384,
                        }
                    ]
                },
            )
        if url.endswith("/v1/models/gpt-4o-mini") and "openai" in url:
            return httpx.Response(
                200,
                json={
                    "id": "gpt-4o-mini",
                    "owned_by": "openai",
                    "context_length": 128000,
                    "max_output_tokens": 16384,
                },
            )
        if url.endswith("/v1/models") and "anthropic" in url:
            assert request.headers.get("x-api-key") == "sk-ant-env-secret"
            assert "Authorization" not in request.headers
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "claude-sonnet-4-20250514",
                            "display_name": "Claude Sonnet 4",
                            "created_at": "2025-05-14T00:00:00Z",
                            "max_input_tokens": 200000,
                            "max_tokens": 64000,
                        }
                    ]
                },
            )
        if url.endswith("/v1beta/models") and "googleapis" in url:
            assert request.headers.get("x-goog-api-key") == "gem-secret"
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-2.5-flash",
                            "displayName": "Gemini 2.5 Flash",
                            "description": "Fast multimodal model",
                            "inputTokenLimit": 1048576,
                            "outputTokenLimit": 65536,
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                },
            )
        if url.endswith("/v1beta/models/gemini-2.5-flash"):
            return httpx.Response(
                200,
                json={
                    "name": "models/gemini-2.5-flash",
                    "displayName": "Gemini 2.5 Flash",
                    "inputTokenLimit": 1048576,
                    "outputTokenLimit": 65536,
                    "supportedGenerationMethods": ["generateContent"],
                },
            )
        return httpx.Response(404, text="not found")

    gw = AIGateway(vault=vault, transport=httpx.MockTransport(handler))

    # OpenAI (vault secret)
    oai = AIProviderProfile(
        profile_id="oai",
        name="OpenAI",
        protocol="openai_compat",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        secret_key="ai_profile_oai_token",
        secret_source="vault",
    )
    oai_list = await gw.list_models(oai)
    assert oai_list.ok and len(oai_list.models) == 1
    assert oai_list.models[0].id == "gpt-4o-mini"
    assert oai_list.models[0].context_window == 128000

    oai_info, err = await gw.get_model_info(oai, "gpt-4o-mini")
    assert err is None and oai_info is not None and oai_info.max_output_tokens == 16384

    # Anthropic (env secret)
    anth = AIProviderProfile(
        profile_id="anth",
        name="Claude",
        protocol="anthropic_compat",
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4-20250514",
        auth_header_mode="x_api_key",
        secret_source="env",
        secret_env_var="TEST_ANTHROPIC_KEY",
    )
    anth_list = await gw.list_models(anth)
    assert anth_list.ok and anth_list.models[0].display_name == "Claude Sonnet 4"
    assert anth_list.models[0].context_window == 200000

    # Gemini (explicit token)
    gem = AIProviderProfile(
        profile_id="gem",
        name="Gemini",
        protocol="gemini_compat",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
    )
    gem_list = await gw.list_models(gem, explicit_token="gem-secret")
    assert gem_list.ok and gem_list.models[0].id == "gemini-2.5-flash"
    assert gem_list.models[0].context_window == 1048576
    assert "generateContent" in gem_list.models[0].capabilities

    gem_info, g_err = await gw.get_model_info(gem, "gemini-2.5-flash", explicit_token="gem-secret")
    assert g_err is None and gem_info is not None and gem_info.outputTokenLimit if hasattr(gem_info, "outputTokenLimit") else gem_info.max_output_tokens == 65536


@pytest.mark.asyncio
async def test_nobitex_and_ccxt_api_pair_and_timeframe_discovery() -> None:
    def nb_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/market/stats":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "stats": {
                        "sol-usdt": {"latest": "185.5", "volumeSrc": "12000", "isClosed": False},
                        "eth-rls": {"latest": "1800000000", "volumeSrc": "50", "isClosed": False},
                        "old-usdt": {"latest": "1.0", "isClosed": True},
                    },
                },
            )
        if request.url.path == "/margin/markets/list":
            return httpx.Response(200, json={"status": "ok", "markets": {"SOLUSDT": {"active": True}}})
        return httpx.Response(404, json={"status": "failed"})

    nb = NobitexAdapter(config=NobitexAccountConfig(), transport=httpx.MockTransport(nb_handler))
    pairs = await nb.fetch_available_pairs(include_margin=True)
    symbols = {p.symbol: p for p in pairs}
    assert "SOL/USDT" in symbols
    assert symbols["SOL/USDT"].market_type == "margin"
    assert symbols["SOL/USDT"].last_price == 185.5
    assert "ETHIRT" in symbols
    assert symbols["ETHIRT"].last_price == 180_000_000.0  # RLS -> IRT conversion
    assert "OLD/USDT" not in symbols  # closed market skipped
    assert "15m" in nb.get_supported_timeframes() and "4h" in nb.get_supported_timeframes()

    # Mock CCXT client for pair + timeframe discovery
    class FakeCCXTClient:
        timeframes = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h"}

        async def load_markets(self) -> dict[str, Any]:
            return {
                "AVAX/USDT": {"symbol": "AVAX/USDT", "base": "AVAX", "quote": "USDT", "spot": True, "active": True},
                "DEAD/USDT": {"symbol": "DEAD/USDT", "base": "DEAD", "quote": "USDT", "spot": True, "active": False},
            }

        async def close(self) -> None:
            return None

    cx = CCXTAdapter(config=CCXTAccountConfig(account_id="bin_test", exchange_id="binance"))
    cx._client = FakeCCXTClient()
    cx_pairs = await cx.fetch_available_pairs(active_only=True)
    assert [p.symbol for p in cx_pairs] == ["AVAX/USDT"]
    assert await cx.fetch_supported_timeframes() == ["5m", "15m", "1h", "4h"]


@pytest.mark.asyncio
async def test_engine_runs_only_configured_api_pairs_and_purges_deleted_ai_secret(tmp_path: Path) -> None:
    engine = EMTraderEngine(data_dir=tmp_path)
    engine.vault.initialize("master-pass-123")
    await engine.start()
    try:
        # 1. Verify no hardcoded default active pairs exist
        assert LocalSettings().active_pairs == []
        assert engine.get_active_pairs() == []
        empty_res = await engine.run_active_pairs_cycle()
        assert len(empty_res) == 1
        assert empty_res[0]["executed"] is False
        assert "No active API pairs configured" in empty_res[0]["reason"]

        # 2. Verify deleting AI profile purges vault secret and clears role assignment
        engine.vault.set_secret("ai_profile_p1_token", "sk-secret-to-purge")
        engine.settings.ai_profiles["p1"] = AIProviderProfile(
            profile_id="p1",
            name="P1",
            secret_key="ai_profile_p1_token",
        )
        engine.settings.ai_role_assignments["signal_supervisor"] = "p1"
        assert engine.delete_ai_profile("p1") is True
        assert "p1" not in engine.settings.ai_profiles
        assert engine.settings.ai_role_assignments["signal_supervisor"] == ""
        assert engine.vault.has_secret("ai_profile_p1_token") is False

        # 3. Configure an API-discovered pair with custom timeframes and run cycle
        engine.settings.active_timeframes = TimeframeConfig(regime="1d", setup="4h", entry="30m")
        engine.settings.active_pairs = [
            TradingPairSelection(
                symbol="SOL/USDT",
                source="nobitex",
                market_type="spot",
                enabled=True,
                entry_tf="5m",
                from_api=True,
            )
        ]

        fetched_calls: list[tuple[str, str]] = []

        async def fake_fetch_ohlcv(symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
            fetched_calls.append((symbol, timeframe))
            now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
            bars = 60
            times = [now - timedelta(minutes=5 * (bars - i)) for i in range(bars)]
            closes = 180.0 * np.exp(np.cumsum(np.full(bars, 0.002)))
            return pd.DataFrame(
                {
                    "open_time": times,
                    "open": closes * 0.999,
                    "high": closes * 1.002,
                    "low": closes * 0.998,
                    "close": closes,
                    "volume": np.full(bars, 25.0),
                }
            )

        engine.nobitex.fetch_ohlcv = fake_fetch_ohlcv  # type: ignore[method-assign]
        res_list = await engine.run_active_pairs_cycle()
        assert len(res_list) == 1
        assert res_list[0]["symbol"] == "SOL/USDT"
        assert res_list[0]["timeframes"] == {"regime": "1d", "setup": "4h", "entry": "5m"}
        assert ("SOL/USDT", "5m") in fetched_calls
        assert ("SOL/USDT", "4h") in fetched_calls
        assert ("SOL/USDT", "1d") in fetched_calls
        sig = res_list[0]["signal"]
        assert sig.symbol == "SOL/USDT"
        assert sig.context.entry_tf == "5m"
        assert sig.context.setup_tf == "4h"
        assert sig.context.regime_tf == "1d"
    finally:
        await engine.shutdown()
