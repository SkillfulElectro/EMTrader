"""Deterministic Hard Risk Firewall."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.config_schema import AIAuthorityLevel, HardSafetyConfig
from core.models.signal import MarketType, SignalAction, UnifiedSignal


@dataclass
class PortfolioRiskState:
    equity: float
    daily_pnl_pct: float = 0.0
    drawdown_pct: float = 0.0
    open_positions_count: int = 0
    correlation_group_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class FirewallDecision:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    bypassed_under_full_control: bool = False


class HardRiskFirewall:
    """Pure-code deterministic risk engine.

    Enforced at all times by default. Under Level 5 (Full Control), if and only if
    ``safety.keep_firewall_under_full_control`` is explicitly toggled OFF by the user,
    risk caps may be bypassed — EXCEPT the manual Emergency Kill Switch, which ALWAYS
    halts trading immediately.
    """

    def __init__(self, safety: HardSafetyConfig) -> None:
        self.safety = safety

    def evaluate(
        self,
        signal: UnifiedSignal,
        state: PortfolioRiskState,
        ai_level: int = int(AIAuthorityLevel.BOUNDED_SELF_TUNER),
        correlation_group: str = "default",
    ) -> FirewallDecision:
        # Kill switch is ALWAYS active regardless of AI level or firewall toggle
        if self.safety.emergency_kill_switch:
            return FirewallDecision(allowed=False, reasons=["EMERGENCY_KILL_SWITCH_ACTIVE"])

        if signal.action == SignalAction.HOLD:
            return FirewallDecision(allowed=True)

        # Allow risk-reducing close actions even when limits are tight
        if signal.action in {SignalAction.CLOSE_LONG, SignalAction.CLOSE_SHORT, SignalAction.SELL_SPOT}:
            return FirewallDecision(allowed=True)

        # Full Control override check
        if (
            int(ai_level) == int(AIAuthorityLevel.FULL_CONTROL)
            and not self.safety.keep_firewall_under_full_control
        ):
            return FirewallDecision(allowed=True, bypassed_under_full_control=True)

        reasons: list[str] = []

        # 1. Spot no-short rule
        if self.safety.enforce_spot_no_short and signal.market_type == MarketType.SPOT and signal.is_short_action:
            reasons.append("SPOT_NO_SHORT_VIOLATION")

        # 2. Daily loss limit
        if state.daily_pnl_pct <= -abs(self.safety.max_daily_loss_pct):
            reasons.append(
                f"DAILY_LOSS_LIMIT_BREACHED ({state.daily_pnl_pct:.2f}% <= -{self.safety.max_daily_loss_pct:.2f}%)"
            )

        # 3. Max drawdown limit
        if state.drawdown_pct >= abs(self.safety.max_drawdown_pct):
            reasons.append(
                f"MAX_DRAWDOWN_BREACHED ({state.drawdown_pct:.2f}% >= {self.safety.max_drawdown_pct:.2f}%)"
            )

        # 4. Max open positions
        if signal.is_entry_action and state.open_positions_count >= self.safety.max_open_positions:
            reasons.append(
                f"MAX_OPEN_POSITIONS_REACHED ({state.open_positions_count}/{self.safety.max_open_positions})"
            )

        # 5. Correlation group cap
        group_count = state.correlation_group_counts.get(correlation_group, 0)
        if signal.is_entry_action and group_count >= self.safety.max_per_correlation_group:
            reasons.append(
                f"CORRELATION_GROUP_CAP ({correlation_group}: {group_count}/{self.safety.max_per_correlation_group})"
            )

        # 6. Leverage ceiling
        if signal.futures_or_margin is not None:
            if signal.futures_or_margin.leverage > self.safety.max_leverage:
                reasons.append(
                    f"LEVERAGE_CEILING_EXCEEDED ({signal.futures_or_margin.leverage}x > {self.safety.max_leverage}x)"
                )

        # 7. Per-trade risk cap
        if signal.sizing.risk_pct > self.safety.max_risk_per_trade_pct:
            reasons.append(
                f"RISK_PER_TRADE_EXCEEDED ({signal.sizing.risk_pct:.2f}% > {self.safety.max_risk_per_trade_pct:.2f}%)"
            )

        return FirewallDecision(allowed=len(reasons) == 0, reasons=reasons)
