"""AI Supervisor enforcing Authority Levels 0-5, Meta-Labeling, and Structured Review."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.ai.gateway import AIGateway
from core.ai.memory import FinMemStore
from core.ai.mutation_ledger import MutationLedger
from core.config_schema import AIAuthorityLevel, AIProviderProfile, StrategyConfig
from core.models.signal import UnifiedSignal


class StructuredReviewOutput(BaseModel):
    """TradingAgents-style structured review output (compatible with LCD JSON schema)."""

    decision: Literal["approve", "veto", "resize"]
    win_probability: float = Field(..., ge=0.0, le=1.0)
    size_multiplier: float = Field(..., ge=0.0, le=2.0)
    analyst_summary: str
    bull_case: str
    bear_case: str
    risk_review: str


class ProposedMutationOutput(BaseModel):
    should_mutate: bool
    path: str | None = None
    new_value: float | None = None
    rationale: str


@dataclass
class SupervisionResult:
    signal: UnifiedSignal
    approved: bool
    vetoed: bool
    resized: bool
    advisory_only: bool
    review: StructuredReviewOutput | None = None
    ai_level: int = 0
    note: str = ""


class AISupervisor:
    """Coordinates AI signal supervision and config self-tuning across Authority Levels 0-5."""

    def __init__(
        self,
        gateway: AIGateway,
        memory: FinMemStore | None = None,
        ledger: MutationLedger | None = None,
    ) -> None:
        self.gateway = gateway
        self.memory = memory
        self.ledger = ledger

    def permissions_for_level(self, ai_level: int) -> dict[str, bool]:
        lvl = int(ai_level)
        return {
            "ai_enabled": lvl >= AIAuthorityLevel.ADVISORY,
            "can_advise": lvl >= AIAuthorityLevel.ADVISORY,
            "can_veto_or_resize": lvl >= AIAuthorityLevel.SIGNAL_SUPERVISOR,
            "can_propose_bounded_edits": lvl >= AIAuthorityLevel.BOUNDED_SELF_TUNER,
            "can_auto_promote_dsr": lvl >= AIAuthorityLevel.HIGH_AUTONOMY,
            "can_full_control": lvl >= AIAuthorityLevel.FULL_CONTROL,
        }

    async def supervise_signal(
        self,
        signal: UnifiedSignal,
        ai_level: int,
        profile: AIProviderProfile | None = None,
        market_snapshot: dict[str, Any] | None = None,
    ) -> SupervisionResult:
        lvl = int(ai_level)
        sig = signal.model_copy(deep=True)
        sig.context.ai_power_level = lvl

        # Level 0: Off (Quant Only)
        if lvl <= AIAuthorityLevel.OFF or profile is None:
            return SupervisionResult(
                signal=sig,
                approved=True,
                vetoed=False,
                resized=False,
                advisory_only=False,
                ai_level=lvl,
                note="Quant-only execution (AI Level 0 or no profile assigned).",
            )

        memories_text = ""
        if self.memory is not None:
            mems = await self.memory.retrieve_relevant(sig.context.regime_state, symbol=sig.symbol, top_k=4)
            if mems:
                memories_text = "\n".join(f"- [{m.regime_state}] {m.summary}" for m in mems)

        sys_prompt = (
            "You are EMTrader's quantitative risk & meta-labeling supervisor. "
            "Evaluate the candidate trade objectively using Bull/Bear arguments and risk review. "
            "Return strictly valid JSON matching the schema."
        )
        user_prompt = (
            f"Candidate signal: {sig.model_dump_json()}\n"
            f"Market snapshot: {market_snapshot or {}}\n"
            f"Relevant past regime memories:\n{memories_text or 'None'}"
        )

        review, gw_resp = await self.gateway.complete_structured(
            profile=profile,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            response_model=StructuredReviewOutput,
            schema_name="signal_supervision_review",
        )

        if review is None:
            return SupervisionResult(
                signal=sig,
                approved=True,
                vetoed=False,
                resized=False,
                advisory_only=(lvl == AIAuthorityLevel.ADVISORY),
                ai_level=lvl,
                note=f"AI gateway fallback ({gw_resp.error}); passing quant signal unchanged.",
            )

        sig.context.ai_model = profile.model
        sig.context.confidence = review.win_probability
        sig.context.bull_case = review.bull_case
        sig.context.bear_case = review.bear_case
        sig.context.risk_notes = review.risk_review
        sig.context.reason = review.analyst_summary

        # Level 1: Advisory Only — NEVER blocks or resizes orders
        if lvl == AIAuthorityLevel.ADVISORY:
            return SupervisionResult(
                signal=sig,
                approved=True,
                vetoed=False,
                resized=False,
                advisory_only=True,
                review=review,
                ai_level=lvl,
                note="Advisory note attached (Level 1 cannot veto or resize).",
            )

        # Level 2+: Can veto or resize candidate trades
        if review.decision == "veto":
            return SupervisionResult(
                signal=sig,
                approved=False,
                vetoed=True,
                resized=False,
                advisory_only=False,
                review=review,
                ai_level=lvl,
                note=f"Vetoed by AI Supervisor ({profile.model}): {review.risk_review}",
            )

        resized = False
        if review.decision == "resize" or abs(review.size_multiplier - 1.0) > 1e-6:
            mult = max(0.1, min(2.0, review.size_multiplier))
            sig.sizing.kelly_multiplier = round(sig.sizing.kelly_multiplier * mult, 4)
            if sig.sizing.computed_notional is not None:
                sig.sizing.computed_notional = round(sig.sizing.computed_notional * mult, 6)
            if sig.sizing.computed_quantity is not None:
                sig.sizing.computed_quantity = round(sig.sizing.computed_quantity * mult, 8)
            resized = True

        return SupervisionResult(
            signal=sig,
            approved=True,
            vetoed=False,
            resized=resized,
            advisory_only=False,
            review=review,
            ai_level=lvl,
            note="Approved by AI Supervisor.",
        )

    async def propose_config_edit(
        self,
        strategy: StrategyConfig,
        path: str,
        new_value: Any,
        rationale: str,
        regime_state: str,
        ai_model: str,
        ai_level: int,
    ) -> tuple[dict[str, Any], StrategyConfig]:
        """Submit a config edit to the MutationLedger; apply immediately only at Level 5."""
        if self.ledger is None:
            raise RuntimeError("MutationLedger not configured.")

        record = await self.ledger.record_proposal(
            strategy=strategy,
            path=path,
            new_value=new_value,
            rationale=rationale,
            regime_state=regime_state,
            ai_model=ai_model,
            ai_level=ai_level,
        )
        updated_strategy = strategy
        if int(ai_level) == int(AIAuthorityLevel.FULL_CONTROL):
            updated_strategy = await self.ledger.promote_mutation(record["mutation_id"], strategy)
        return record, updated_strategy
