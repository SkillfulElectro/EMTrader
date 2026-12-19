"""Optional non-blocking Multi-Bot Telegram Hub powered by python-telegram-bot[rate-limiter]."""

from __future__ import annotations

import asyncio
import html
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from telegram.constants import ParseMode
from telegram.error import BadRequest, RetryAfter, TelegramError
from telegram.ext import AIORateLimiter, ExtBot

from core.config_schema import TelegramBotChannelConfig, TelegramHubConfig
from core.models.signal import UnifiedSignal
from core.vault import SecretVault

MAX_TELEGRAM_MESSAGE_LEN = 4096


def normalize_telegram_base_url(base_url: str) -> str:
    """Normalize custom Telegram Bot API URLs so PTB appends ``<token>/...`` cleanly.

    Example: ``https://my-proxy.com`` -> ``https://my-proxy.com/bot``
    """
    url = (base_url or "https://api.telegram.org").strip().rstrip("/")
    if not url.endswith("/bot"):
        url = f"{url}/bot"
    return url


def chunk_telegram_text(text: str, max_len: int = MAX_TELEGRAM_MESSAGE_LEN) -> list[str]:
    """Split long messages into line-safe chunks not exceeding ``max_len`` characters."""
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(line) > max_len:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(line), max_len):
                chunks.append(line[i : i + max_len])
        elif len(current) + len(line) > max_len:
            chunks.append(current)
            current = line
        else:
            current += line
    if current:
        chunks.append(current)
    return chunks


def format_signal_html(signal: UnifiedSignal) -> str:
    """Render a UnifiedSignal into clean, escaped HTML for Telegram."""
    sym = html.escape(signal.symbol)
    exch = html.escape(signal.exchange)
    mtype = html.escape(signal.market_type.value.upper())
    action = html.escape(signal.action.value)
    regime = html.escape(signal.context.regime_state)
    reason = html.escape(signal.context.reason or "Quant signal")

    lines = [
        f"<b>EMTrader Signal — {action} {sym}</b>",
        f"Exchange: <code>{exch}</code> | Market: <code>{mtype}</code>",
        f"Entry: <code>{signal.entry_price:.6g}</code> ({html.escape(signal.order_type)})",
    ]
    if signal.stop_loss is not None:
        lines.append(f"Stop Loss: <code>{signal.stop_loss:.6g}</code>")
    if signal.take_profits:
        tp_str = ", ".join(f"{tp.price:.6g} ({tp.close_pct:.0f}%)" for tp in signal.take_profits)
        lines.append(f"Take Profits: <code>{html.escape(tp_str)}</code>")
    if signal.futures_or_margin:
        fm = signal.futures_or_margin
        lines.append(f"Leverage: <code>{fm.leverage:.1f}x</code> ({html.escape(fm.margin_mode)})")
    lines.append(
        f"Regime: <i>{regime}</i> | Confidence: <b>{signal.context.confidence * 100:.0f}%</b> | AI L{signal.context.ai_power_level}"
    )
    lines.append(f"Note: {reason}")
    if signal.context.bull_case:
        lines.append(f"Bull: {html.escape(signal.context.bull_case)}")
    if signal.context.bear_case:
        lines.append(f"Bear: {html.escape(signal.context.bear_case)}")
    return "\n".join(lines)


def format_log_html(level: str, category: str, message: str) -> str:
    lvl = html.escape(level.upper())
    cat = html.escape(category)
    msg = html.escape(message)
    return f"<b>[{lvl}] {cat}</b>\n{msg}"


@dataclass
class _QueuedItem:
    text_html: str
    text_plain: str
    enqueued_at: datetime
    ttl_seconds: int | None = None


class _BotLane:
    """Dedicated non-blocking async delivery lane for one configured Telegram bot."""

    def __init__(
        self,
        config: TelegramBotChannelConfig,
        bot: Any,
    ) -> None:
        self.config = config
        self.bot = bot
        self.queue: asyncio.Queue[_QueuedItem] = asyncio.Queue(maxsize=500)
        self._task: asyncio.Task[None] | None = None
        self.dropped_stale: int = 0
        self.sent_count: int = 0

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def enqueue(self, item: _QueuedItem) -> bool:
        try:
            self.queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    async def _send_chunk(self, chat_id: str | int, chunk_html: str, chunk_plain: str) -> None:
        kwargs: dict[str, Any] = {}
        if self.config.thread_id is not None:
            kwargs["message_thread_id"] = self.config.thread_id

        for attempt in range(3):
            try:
                await self.bot.send_message(
                    chat_id=chat_id,
                    text=chunk_html,
                    parse_mode=ParseMode.HTML,
                    **kwargs,
                )
                self.sent_count += 1
                return
            except RetryAfter as exc:
                await asyncio.sleep(min(float(exc.retry_after), 5.0))
            except BadRequest:
                # Fallback to plain text if HTML entity or formatting is rejected
                await self.bot.send_message(
                    chat_id=chat_id,
                    text=chunk_plain,
                    **kwargs,
                )
                self.sent_count += 1
                return
            except TelegramError:
                if attempt == 2:
                    return
                await asyncio.sleep(0.5 * (attempt + 1))

    async def _worker(self) -> None:
        while True:
            item = await self.queue.get()
            try:
                if item.ttl_seconds is not None:
                    age = (datetime.now(timezone.utc) - item.enqueued_at).total_seconds()
                    if age > item.ttl_seconds:
                        self.dropped_stale += 1
                        continue
                html_chunks = chunk_telegram_text(item.text_html)
                plain_chunks = chunk_telegram_text(item.text_plain)
                for chat in self.config.channel_usernames:
                    chat_target: str | int = int(chat) if chat.lstrip("-").isdigit() else chat
                    for idx, h_chunk in enumerate(html_chunks):
                        p_chunk = plain_chunks[idx] if idx < len(plain_chunks) else h_chunk
                        await self._send_chunk(chat_target, h_chunk, p_chunk)
            finally:
                self.queue.task_done()


class TelegramHub:
    """Manages multiple independent Signal Bots and Log Bots with live hot-reload."""

    def __init__(
        self,
        config: TelegramHubConfig,
        vault: SecretVault | None = None,
        bot_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.config = config
        self.vault = vault
        self._bot_factory = bot_factory or self._default_bot_factory
        self._signal_lanes: dict[str, _BotLane] = {}
        self._log_lanes: dict[str, _BotLane] = {}

    @staticmethod
    def _default_bot_factory(token: str, base_url: str) -> ExtBot:
        return ExtBot(
            token=token,
            base_url=normalize_telegram_base_url(base_url),
            rate_limiter=AIORateLimiter(max_retries=3),
        )

    def _resolve_token(self, bot_cfg: TelegramBotChannelConfig) -> str:
        if self.vault and self.vault.is_unlocked and bot_cfg.bot_token_secret_key:
            return self.vault.get_secret(bot_cfg.bot_token_secret_key, "") or ""
        return ""

    async def start(self) -> None:
        await self.reload(self.config)

    async def stop(self) -> None:
        for lane in list(self._signal_lanes.values()) + list(self._log_lanes.values()):
            await lane.stop()
        self._signal_lanes.clear()
        self._log_lanes.clear()

    async def reload(self, new_config: TelegramHubConfig) -> None:
        """Hot-reload all Signal and Log bot lanes without restarting the application."""
        await self.stop()
        self.config = new_config

        for cfg in self.config.signal_bots:
            if not cfg.enabled or not cfg.channel_usernames:
                continue
            token = self._resolve_token(cfg)
            if not token:
                continue
            bot = self._bot_factory(token, cfg.base_url)
            lane = _BotLane(cfg, bot)
            lane.start()
            self._signal_lanes[cfg.id] = lane

        for cfg in self.config.log_bots:
            if not cfg.enabled or not cfg.channel_usernames:
                continue
            token = self._resolve_token(cfg)
            if not token:
                continue
            bot = self._bot_factory(token, cfg.base_url)
            lane = _BotLane(cfg, bot)
            lane.start()
            self._log_lanes[cfg.id] = lane

    @staticmethod
    def _matches_signal_filters(cfg: TelegramBotChannelConfig, signal: UnifiedSignal) -> bool:
        if cfg.markets and signal.market_type.value not in cfg.markets:
            return False
        if cfg.exchanges and signal.exchange not in cfg.exchanges:
            return False
        if cfg.symbols and signal.symbol not in cfg.symbols:
            return False
        return True

    @staticmethod
    def _matches_log_filters(cfg: TelegramBotChannelConfig, level: str) -> bool:
        if cfg.levels and level.upper() not in {lvl.upper() for lvl in cfg.levels}:
            return False
        return True

    def publish_signal(self, signal: UnifiedSignal, now: datetime | None = None) -> int:
        """Non-blocking enqueue of a signal to all matching Signal Bot lanes."""
        if not self._signal_lanes:
            return 0
        ref_now = now or datetime.now(timezone.utc)
        if signal.is_expired(ref_now):
            return 0
        html_msg = format_signal_html(signal)
        plain_msg = (
            f"EMTrader Signal - {signal.action.value} {signal.symbol} @ {signal.entry_price} "
            f"({signal.exchange}, {signal.market_type.value})"
        )
        enqueued = 0
        for lane in self._signal_lanes.values():
            if self._matches_signal_filters(lane.config, signal):
                if lane.enqueue(
                    _QueuedItem(
                        text_html=html_msg,
                        text_plain=plain_msg,
                        enqueued_at=ref_now,
                        ttl_seconds=self.config.stale_signal_ttl_seconds,
                    )
                ):
                    enqueued += 1
        return enqueued

    def publish_log(self, level: str, category: str, message: str) -> int:
        """Non-blocking enqueue of a log message to all matching Log Bot lanes."""
        if not self._log_lanes:
            return 0
        html_msg = format_log_html(level, category, message)
        plain_msg = f"[{level.upper()}] {category}: {message}"
        enqueued = 0
        for lane in self._log_lanes.values():
            if self._matches_log_filters(lane.config, level):
                if lane.enqueue(
                    _QueuedItem(
                        text_html=html_msg,
                        text_plain=plain_msg,
                        enqueued_at=datetime.now(timezone.utc),
                        ttl_seconds=None,
                    )
                ):
                    enqueued += 1
        return enqueued

    async def flush(self) -> None:
        """Wait for all queued messages across all active bot lanes to finish sending."""
        for lane in list(self._signal_lanes.values()) + list(self._log_lanes.values()):
            await lane.queue.join()

    async def send_test_message(self, bot_cfg: TelegramBotChannelConfig, explicit_token: str | None = None) -> dict[str, Any]:
        token = explicit_token or self._resolve_token(bot_cfg)
        if not token:
            return {"ok": False, "error": "No bot token configured in vault."}
        if not bot_cfg.channel_usernames:
            return {"ok": False, "error": "Add at least one channel username or chat ID."}
        bot = self._bot_factory(token, bot_cfg.base_url)
        text = f"<b>EMTrader Test Message</b>\nBot: <code>{html.escape(bot_cfg.name)}</code>\nConnection verified."
        sent_to: list[str] = []
        try:
            for chat in bot_cfg.channel_usernames:
                target: str | int = int(chat) if chat.lstrip("-").isdigit() else chat
                kwargs: dict[str, Any] = {"parse_mode": ParseMode.HTML}
                if bot_cfg.thread_id is not None:
                    kwargs["message_thread_id"] = bot_cfg.thread_id
                await bot.send_message(chat_id=target, text=text, **kwargs)
                sent_to.append(chat)
            return {"ok": True, "sent_to": sent_to}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
