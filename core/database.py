"""Async SQLite persistence layer for EMTrader."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from core.paths import get_db_path


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS signals (
    signal_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    exchange TEXT NOT NULL,
    symbol TEXT NOT NULL,
    market_type TEXT NOT NULL,
    action TEXT NOT NULL,
    entry_price REAL NOT NULL,
    confidence REAL NOT NULL,
    ai_power_level INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'created',
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_spot_balances (
    account_id TEXT NOT NULL,
    asset TEXT NOT NULL,
    free REAL NOT NULL,
    locked REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (account_id, asset)
);

CREATE TABLE IF NOT EXISTS paper_positions (
    position_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    market_type TEXT NOT NULL,
    side TEXT NOT NULL,
    margin_mode TEXT NOT NULL,
    leverage REAL NOT NULL,
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    mark_price REAL NOT NULL,
    collateral REAL NOT NULL,
    mmr REAL NOT NULL,
    liquidation_price REAL NOT NULL,
    stop_loss REAL,
    take_profits_json TEXT NOT NULL DEFAULT '[]',
    realized_pnl REAL NOT NULL DEFAULT 0.0,
    funding_paid REAL NOT NULL DEFAULT 0.0,
    fees_paid REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'open',
    opened_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    market_type TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    fee REAL NOT NULL,
    realized_pnl REAL NOT NULL DEFAULT 0.0,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    equity REAL NOT NULL,
    spot_value REAL NOT NULL DEFAULT 0.0,
    margin_equity REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS mutation_ledger (
    mutation_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    ai_model TEXT NOT NULL,
    ai_power_level INTEGER NOT NULL,
    path TEXT NOT NULL,
    old_value_json TEXT NOT NULL,
    new_value_json TEXT NOT NULL,
    rationale TEXT NOT NULL,
    regime_state TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'proposed',
    shadow_sharpe REAL,
    control_sharpe REAL,
    shadow_drawdown REAL,
    control_drawdown REAL,
    dsr_score REAL,
    eval_trades INTEGER NOT NULL DEFAULT 0,
    promoted_at TEXT,
    reverted_at TEXT
);

CREATE TABLE IF NOT EXISTS ai_memories (
    memory_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    layer TEXT NOT NULL,
    regime_state TEXT NOT NULL,
    symbol TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 0.5,
    outcome_pnl REAL,
    summary TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    category TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);
"""


class Database:
    """Thin async SQLite wrapper with convenience helpers."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_db_path()
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database not connected. Call await db.connect() first.")
        return self._conn

    async def log_event(
        self,
        level: str,
        category: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        cur = await self.conn.execute(
            "INSERT INTO audit_logs (ts, level, category, message, details_json) VALUES (?, ?, ?, ?, ?)",
            (ts, level.upper(), category, message, json.dumps(details or {}, default=str)),
        )
        await self.conn.commit()
        return int(cur.lastrowid or 0)

    async def fetch_logs(self, level: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if level and level != "ALL":
            cur = await self.conn.execute(
                "SELECT * FROM audit_logs WHERE level = ? ORDER BY id DESC LIMIT ?",
                (level.upper(), limit),
            )
        else:
            cur = await self.conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def record_signal(self, signal_dict: dict[str, Any], status: str = "created") -> None:
        ctx = signal_dict.get("context", {})
        await self.conn.execute(
            """
            INSERT OR REPLACE INTO signals
            (signal_id, created_at, exchange, symbol, market_type, action, entry_price, confidence, ai_power_level, status, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                signal_dict["signal_id"],
                str(signal_dict["created_at"]),
                signal_dict["exchange"],
                signal_dict["symbol"],
                str(signal_dict["market_type"]),
                str(signal_dict["action"]),
                float(signal_dict["entry_price"]),
                float(ctx.get("confidence", 0.5)),
                int(ctx.get("ai_power_level", 0)),
                status,
                json.dumps(signal_dict, default=str),
            ),
        )
        await self.conn.commit()

    async def fetch_signals(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM signals ORDER BY created_at DESC LIMIT ?", (limit,))
        return [dict(r) for r in await cur.fetchall()]

    async def record_equity_snapshot(
        self,
        account_id: str,
        equity: float,
        spot_value: float = 0.0,
        margin_equity: float = 0.0,
        unrealized_pnl: float = 0.0,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        await self.conn.execute(
            """
            INSERT INTO equity_snapshots (account_id, ts, equity, spot_value, margin_equity, unrealized_pnl)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (account_id, ts, equity, spot_value, margin_equity, unrealized_pnl),
        )
        await self.conn.commit()

    async def fetch_equity_curve(self, account_id: str = "control", limit: int = 200) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM equity_snapshots WHERE account_id = ? ORDER BY id DESC LIMIT ?",
            (account_id, limit),
        )
        rows = [dict(r) for r in await cur.fetchall()]
        rows.reverse()
        return rows
