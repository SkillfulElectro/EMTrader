"""FinMem-style layered memory (Yu et al., 2023) scored by recency, regime relevance & importance."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from core.database import Database

LAYER_HALF_LIFE_DAYS: dict[str, float] = {
    "working": 1.0,
    "short": 7.0,
    "long": 60.0,
}


@dataclass
class MemoryEntry:
    memory_id: str
    created_at: str
    layer: str
    regime_state: str
    symbol: str
    importance: float
    outcome_pnl: float | None
    summary: str
    metadata: dict[str, Any]
    score: float = 0.0


class FinMemStore:
    """SQLite-backed layered memory for AI trading reflections and config-edit lessons."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def add_memory(
        self,
        summary: str,
        regime_state: str,
        layer: str = "short",
        symbol: str = "",
        importance: float = 0.6,
        outcome_pnl: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        mem_id = f"mem_{uuid.uuid4().hex[:12]}"
        ts = datetime.now(timezone.utc).isoformat()
        await self.db.conn.execute(
            """
            INSERT INTO ai_memories
            (memory_id, created_at, layer, regime_state, symbol, importance, outcome_pnl, summary, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mem_id,
                ts,
                layer if layer in LAYER_HALF_LIFE_DAYS else "short",
                regime_state,
                symbol,
                float(max(0.0, min(1.0, importance))),
                outcome_pnl,
                summary,
                json.dumps(metadata or {}, default=str),
            ),
        )
        await self.db.conn.commit()
        return mem_id

    async def retrieve_relevant(
        self,
        current_regime: str,
        symbol: str = "",
        top_k: int = 6,
        now: datetime | None = None,
    ) -> list[MemoryEntry]:
        """Score stored memories by recency decay + regime match + symbol match + importance."""
        ref_now = now or datetime.now(timezone.utc)
        cur = await self.db.conn.execute("SELECT * FROM ai_memories ORDER BY created_at DESC LIMIT 200")
        rows = await cur.fetchall()

        scored: list[MemoryEntry] = []
        for row in rows:
            created = datetime.fromisoformat(row["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (ref_now - created).total_seconds() / 86400.0)
            half_life = LAYER_HALF_LIFE_DAYS.get(row["layer"], 7.0)
            recency = math.exp(-math.log(2.0) * age_days / half_life)

            regime_match = 1.0 if row["regime_state"] == current_regime else 0.25
            symbol_bonus = 0.20 if (symbol and row["symbol"] == symbol) else 0.0
            importance = float(row["importance"])

            total_score = 0.40 * recency + 0.35 * regime_match + 0.25 * importance + symbol_bonus
            scored.append(
                MemoryEntry(
                    memory_id=row["memory_id"],
                    created_at=row["created_at"],
                    layer=row["layer"],
                    regime_state=row["regime_state"],
                    symbol=row["symbol"],
                    importance=importance,
                    outcome_pnl=row["outcome_pnl"],
                    summary=row["summary"],
                    metadata=json.loads(row["metadata_json"] or "{}"),
                    score=total_score,
                )
            )

        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:top_k]
