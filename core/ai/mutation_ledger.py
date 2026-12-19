"""Immutable Mutation Ledger for AI config edits, Shadow A/B evaluation, and DSR gating."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from core.config_schema import AIAuthorityLevel, StrategyConfig
from core.database import Database
from core.quant.dsr_gate import DSRResult, compute_deflated_sharpe_ratio


def get_by_dot_path(data: dict[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"Path not found: {path}")
    return cur


def set_by_dot_path(data: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    parts = path.split(".")
    cur: Any = data
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value
    return data


class MutationValidationError(ValueError):
    """Raised when a proposed AI mutation violates authority or numeric bounds."""


class MutationLedger:
    """Append-only SQLite ledger of AI-proposed strategy mutations and their DSR trials."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def count_trials(self) -> int:
        cur = await self.db.conn.execute("SELECT COUNT(*) AS cnt FROM mutation_ledger")
        row = await cur.fetchone()
        return max(1, int(row["cnt"]) if row else 1)

    async def last_mutation_time(self) -> datetime | None:
        cur = await self.db.conn.execute(
            "SELECT created_at FROM mutation_ledger ORDER BY created_at DESC LIMIT 1"
        )
        row = await cur.fetchone()
        if not row:
            return None
        dt = datetime.fromisoformat(row["created_at"])
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    async def validate_proposal(
        self,
        strategy: StrategyConfig,
        path: str,
        new_value: Any,
        ai_level: int,
        now: datetime | None = None,
    ) -> tuple[Any, Any]:
        """Validate whether an AI mutation is permitted at ``ai_level``."""
        if int(ai_level) < int(AIAuthorityLevel.BOUNDED_SELF_TUNER):
            raise MutationValidationError(
                f"AI Level {ai_level} is not permitted to propose strategy mutations."
            )

        cfg_dict = strategy.model_dump(mode="json")
        old_value = get_by_dot_path(cfg_dict, path)
        rules = strategy.ai_supervisor

        # Levels 3 and 4 enforce bounded mutation rules; Level 5 (Full Control) edits freely
        if int(ai_level) == int(AIAuthorityLevel.BOUNDED_SELF_TUNER):
            if path not in rules.allowed_mutation_paths:
                raise MutationValidationError(f"Path '{path}' is not in allowed_mutation_paths.")

            if path in rules.bounds and isinstance(new_value, (int, float)):
                bound = rules.bounds[path]
                if not (bound.min <= float(new_value) <= bound.max):
                    raise MutationValidationError(
                        f"Value {new_value} for '{path}' outside bounds [{bound.min}, {bound.max}]."
                    )

            if isinstance(old_value, (int, float)) and isinstance(new_value, (int, float)) and old_value != 0:
                delta_pct = abs(float(new_value) - float(old_value)) / abs(float(old_value)) * 100.0
                if delta_pct > rules.max_delta_per_edit_pct + 1e-9:
                    raise MutationValidationError(
                        f"Delta {delta_pct:.1f}% exceeds max_delta_per_edit_pct ({rules.max_delta_per_edit_pct}%)."
                    )

            if rules.min_cooldown_minutes > 0:
                last_ts = await self.last_mutation_time()
                if last_ts is not None:
                    ref_now = now or datetime.now(timezone.utc)
                    elapsed_min = (ref_now - last_ts).total_seconds() / 60.0
                    if elapsed_min < rules.min_cooldown_minutes:
                        raise MutationValidationError(
                            f"Cooldown active ({elapsed_min:.1f}m < {rules.min_cooldown_minutes}m)."
                        )

        return old_value, new_value

    async def record_proposal(
        self,
        strategy: StrategyConfig,
        path: str,
        new_value: Any,
        rationale: str,
        regime_state: str,
        ai_model: str,
        ai_level: int,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        old_value, validated_new = await self.validate_proposal(
            strategy=strategy,
            path=path,
            new_value=new_value,
            ai_level=ai_level,
            now=now,
        )
        mut_id = f"mut_{uuid.uuid4().hex[:12]}"
        ts = (now or datetime.now(timezone.utc)).isoformat()
        status = "promoted" if int(ai_level) == int(AIAuthorityLevel.FULL_CONTROL) else "shadow_eval"
        promoted_at = ts if status == "promoted" else None

        await self.db.conn.execute(
            """
            INSERT INTO mutation_ledger
            (mutation_id, created_at, ai_model, ai_power_level, path, old_value_json, new_value_json,
             rationale, regime_state, status, promoted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mut_id,
                ts,
                ai_model,
                int(ai_level),
                path,
                json.dumps(old_value),
                json.dumps(validated_new),
                rationale,
                regime_state,
                status,
                promoted_at,
            ),
        )
        await self.db.conn.commit()
        return await self.get_mutation(mut_id)

    async def evaluate_shadow(
        self,
        mutation_id: str,
        shadow_returns: list[float],
        control_returns: list[float],
        shadow_drawdown: float,
        control_drawdown: float,
        dsr_threshold: float = 0.95,
        ai_level: int = int(AIAuthorityLevel.BOUNDED_SELF_TUNER),
    ) -> tuple[dict[str, Any], DSRResult]:
        trials = await self.count_trials()
        dsr_res = compute_deflated_sharpe_ratio(shadow_returns, num_trials=trials, threshold=dsr_threshold)
        ctrl_res = compute_deflated_sharpe_ratio(control_returns, num_trials=1, threshold=dsr_threshold)

        beats_control = (
            dsr_res.passed
            and dsr_res.observed_sharpe > ctrl_res.observed_sharpe
            and shadow_drawdown <= control_drawdown * 1.10 + 1e-6
        )

        if int(ai_level) >= int(AIAuthorityLevel.HIGH_AUTONOMY) and beats_control:
            status = "promoted"
            promoted_at = datetime.now(timezone.utc).isoformat()
        elif beats_control:
            status = "ready_for_manual_promote"
            promoted_at = None
        else:
            status = "rejected_dsr"
            promoted_at = None

        await self.db.conn.execute(
            """
            UPDATE mutation_ledger
            SET shadow_sharpe = ?, control_sharpe = ?, shadow_drawdown = ?, control_drawdown = ?,
                dsr_score = ?, eval_trades = ?, status = ?, promoted_at = COALESCE(promoted_at, ?)
            WHERE mutation_id = ?
            """,
            (
                dsr_res.observed_sharpe,
                ctrl_res.observed_sharpe,
                shadow_drawdown,
                control_drawdown,
                dsr_res.dsr,
                len(shadow_returns),
                status,
                promoted_at,
                mutation_id,
            ),
        )
        await self.db.conn.commit()
        return await self.get_mutation(mutation_id), dsr_res

    async def promote_mutation(self, mutation_id: str, strategy: StrategyConfig) -> StrategyConfig:
        mut = await self.get_mutation(mutation_id)
        cfg_dict = strategy.model_dump(mode="json")
        set_by_dot_path(cfg_dict, mut["path"], json.loads(mut["new_value_json"]))
        updated = StrategyConfig.model_validate(cfg_dict)
        ts = datetime.now(timezone.utc).isoformat()
        await self.db.conn.execute(
            "UPDATE mutation_ledger SET status = 'promoted', promoted_at = ? WHERE mutation_id = ?",
            (ts, mutation_id),
        )
        await self.db.conn.commit()
        return updated

    async def revert_mutation(self, mutation_id: str, strategy: StrategyConfig) -> StrategyConfig:
        mut = await self.get_mutation(mutation_id)
        cfg_dict = strategy.model_dump(mode="json")
        set_by_dot_path(cfg_dict, mut["path"], json.loads(mut["old_value_json"]))
        updated = StrategyConfig.model_validate(cfg_dict)
        ts = datetime.now(timezone.utc).isoformat()
        await self.db.conn.execute(
            "UPDATE mutation_ledger SET status = 'reverted', reverted_at = ? WHERE mutation_id = ?",
            (ts, mutation_id),
        )
        await self.db.conn.commit()
        return updated

    async def get_mutation(self, mutation_id: str) -> dict[str, Any]:
        cur = await self.db.conn.execute(
            "SELECT * FROM mutation_ledger WHERE mutation_id = ?", (mutation_id,)
        )
        row = await cur.fetchone()
        if not row:
            raise KeyError(f"Mutation not found: {mutation_id}")
        return dict(row)

    async def list_mutations(self, limit: int = 100) -> list[dict[str, Any]]:
        cur = await self.db.conn.execute(
            "SELECT * FROM mutation_ledger ORDER BY created_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in await cur.fetchall()]
