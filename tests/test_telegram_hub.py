"""Tests for optional Multi-Bot Telegram Hub (mocked PTB, routing, URL norm, chunking, hot-reload)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from telegram.error import BadRequest, RetryAfter

from core.config_schema import TelegramBotChannelConfig, TelegramHubConfig
from core.models.signal import MarketType, SignalAction, UnifiedSignal
from core.vault import SecretVault
from integrations.telegram_hub import (
    TelegramHub,
    chunk_telegram_text,
    normalize_telegram_base_url,
)


class FakePTBBot:
    def __init__(self, token: str, base_url: str, fail_html_once: bool = False, retry_after_once: bool = False) -> None:
        self.token = token
        self.base_url = base_url
        self.sent: list[dict[str, Any]] = []
        self._fail_html = fail_html_once
        self._retry_after = retry_after_once

    async def send_message(self, chat_id: str | int, text: str, parse_mode: str | None = None, **kwargs: Any) -> None:
        if self._retry_after:
            self._retry_after = False
            raise RetryAfter(0.01)
        if self._fail_html and parse_mode is not None:
            self._fail_html = False
            raise BadRequest("Can't parse entities")
        self.sent.append({"chat_id": chat_id, "text": text, "parse_mode": parse_mode, "kwargs": kwargs})


def test_url_normalization_and_chunking() -> None:
    assert normalize_telegram_base_url("https://my-proxy.com") == "https://my-proxy.com/bot"
    assert normalize_telegram_base_url("https://my-proxy.com/") == "https://my-proxy.com/bot"
    assert normalize_telegram_base_url("https://api.telegram.org/bot") == "https://api.telegram.org/bot"

    long_text = "\n".join(f"Line {i}: " + ("x" * 100) for i in range(60))
    chunks = chunk_telegram_text(long_text, max_len=4096)
    assert len(chunks) >= 2
    assert all(len(c) <= 4096 for c in chunks)


@pytest.mark.asyncio
async def test_multi_bot_routing_fallback_and_hot_reload(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "vault.enc")
    vault.initialize("TelegramPass123")
    vault.set_secret("tok_sig_1", "111:SIG_BOT_1")
    vault.set_secret("tok_sig_2", "222:SIG_BOT_2")
    vault.set_secret("tok_log_1", "333:LOG_BOT_1")

    created_bots: dict[str, FakePTBBot] = {}

    def factory(token: str, base_url: str) -> FakePTBBot:
        bot = FakePTBBot(
            token=token,
            base_url=normalize_telegram_base_url(base_url),
            fail_html_once=(token == "111:SIG_BOT_1"),
            retry_after_once=(token == "333:LOG_BOT_1"),
        )
        created_bots[token] = bot
        return bot

    cfg = TelegramHubConfig(
        signal_bots=[
            TelegramBotChannelConfig(
                id="sig1",
                name="BTC Signals",
                enabled=True,
                base_url="https://proxy.example.com",
                bot_token_secret_key="tok_sig_1",
                channel_usernames=["@btc_signals"],
                symbols=["BTC/USDT"],
            ),
            TelegramBotChannelConfig(
                id="sig2",
                name="ETH Signals",
                enabled=True,
                base_url="https://api.telegram.org",
                bot_token_secret_key="tok_sig_2",
                channel_usernames=["-100999888"],
                symbols=["ETH/USDT"],
            ),
        ],
        log_bots=[
            TelegramBotChannelConfig(
                id="log1",
                name="Risk & Error Logs",
                enabled=True,
                base_url="https://api.telegram.org",
                bot_token_secret_key="tok_log_1",
                channel_usernames=["-100777666"],
                levels=["ERROR", "RISK_VETO"],
            )
        ],
    )

    hub = TelegramHub(config=cfg, vault=vault, bot_factory=factory)
    await hub.start()
    try:
        # BTC signal goes ONLY to sig1 (not sig2), and BadRequest falls back to plain text
        btc_sig = UnifiedSignal(
            symbol="BTC/USDT",
            market_type=MarketType.SPOT,
            action=SignalAction.BUY_SPOT,
            entry_price=95_000.0,
        )
        assert hub.publish_signal(btc_sig) == 1

        # Stale/expired signal is dropped immediately
        expired_sig = UnifiedSignal(
            symbol="BTC/USDT",
            market_type=MarketType.SPOT,
            action=SignalAction.BUY_SPOT,
            entry_price=95_000.0,
            valid_until=datetime.now(timezone.utc) - timedelta(minutes=5),
        )
        assert hub.publish_signal(expired_sig) == 0

        # INFO log filtered out; RISK_VETO log delivered (after RetryAfter retry)
        assert hub.publish_log("INFO", "ENGINE", "ignored") == 0
        assert hub.publish_log("RISK_VETO", "FIREWALL", "Blocked over-leveraged trade") == 1

        await hub.flush()

        assert len(created_bots["111:SIG_BOT_1"].sent) == 1
        assert created_bots["111:SIG_BOT_1"].sent[0]["parse_mode"] is None  # plain-text fallback
        assert created_bots["111:SIG_BOT_1"].base_url == "https://proxy.example.com/bot"
        assert len(created_bots["222:SIG_BOT_2"].sent) == 0
        assert len(created_bots["333:LOG_BOT_1"].sent) == 1
        assert created_bots["333:LOG_BOT_1"].sent[0]["chat_id"] == -100777666

        # Live hot-reload disables all bots cleanly
        await hub.reload(TelegramHubConfig())
        assert hub.publish_signal(btc_sig) == 0
    finally:
        await hub.stop()
