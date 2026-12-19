"""Unified Signal Envelope covering Spot, Perpetual Futures, Delivery Futures, and Margin."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class MarketType(str, Enum):
    SPOT = "spot"
    FUTURES_PERP = "futures_perp"
    FUTURES_DELIVERY = "futures_delivery"
    MARGIN = "margin"


class SignalAction(str, Enum):
    BUY_SPOT = "BUY_SPOT"
    SELL_SPOT = "SELL_SPOT"
    OPEN_LONG = "OPEN_LONG"
    OPEN_SHORT = "OPEN_SHORT"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"
    UPDATE_SL_TP = "UPDATE_SL_TP"
    HOLD = "HOLD"


class TakeProfitTarget(BaseModel):
    price: float = Field(..., gt=0)
    close_pct: float = Field(..., gt=0, le=100)


class SignalSizing(BaseModel):
    mode: Literal["risk_pct", "kelly_vol", "fixed_quote"] = "kelly_vol"
    risk_pct: float = Field(default=1.0, ge=0.0, le=100.0)
    fixed_quote_amount: float | None = Field(default=None, ge=0.0)
    kelly_multiplier: float = Field(default=0.25, ge=0.0, le=2.0)
    vol_scalar: float = Field(default=1.0, ge=0.0, le=5.0)
    computed_notional: float | None = Field(default=None, ge=0.0)
    computed_quantity: float | None = Field(default=None, ge=0.0)


class FuturesOrMarginSpec(BaseModel):
    margin_mode: Literal["isolated", "cross"] = "isolated"
    leverage: float = Field(default=1.0, ge=1.0, le=125.0)
    reduce_only: bool = False
    position_mode: Literal["one_way", "hedge"] = "one_way"


class SignalContext(BaseModel):
    regime_tf: str = "4h"
    setup_tf: str = "1h"
    entry_tf: str = "15m"
    regime_state: str = "unknown"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    ai_power_level: int = Field(default=3, ge=0, le=5)
    ai_model: str | None = None
    reason: str = ""
    bull_case: str | None = None
    bear_case: str | None = None
    risk_notes: str | None = None


class UnifiedSignal(BaseModel):
    signal_id: str = Field(default_factory=lambda: f"sig_{uuid.uuid4().hex[:12]}")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    valid_until: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc) + timedelta(minutes=15)
    )
    exchange: str = "paper"  # nobitex, ccxt:binance, paper
    symbol: str
    market_type: MarketType = MarketType.SPOT
    action: SignalAction = SignalAction.HOLD
    order_type: Literal["market", "limit", "stop_market", "stop_limit"] = "market"
    entry_price: float = Field(..., gt=0)
    entry_zone: tuple[float, float] | None = None
    stop_loss: float | None = Field(default=None, gt=0)
    take_profits: list[TakeProfitTarget] = Field(default_factory=list)
    sizing: SignalSizing = Field(default_factory=SignalSizing)
    futures_or_margin: FuturesOrMarginSpec | None = None
    context: SignalContext = Field(default_factory=SignalContext)

    def is_expired(self, now: datetime | None = None) -> bool:
        ref = now or datetime.now(timezone.utc)
        valid_until = self.valid_until
        if valid_until.tzinfo is None:
            valid_until = valid_until.replace(tzinfo=timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        return ref > valid_until

    @property
    def is_short_action(self) -> bool:
        return self.action == SignalAction.OPEN_SHORT

    @property
    def is_entry_action(self) -> bool:
        return self.action in {
            SignalAction.BUY_SPOT,
            SignalAction.OPEN_LONG,
            SignalAction.OPEN_SHORT,
        }
