"""Unified ExecutionAdapter interface shared by Paper Broker, Nobitex, and CCXT."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from core.models.signal import UnifiedSignal


@dataclass
class MarketPairInfo:
    """Trading pair discovered live from an exchange API."""

    symbol: str
    base: str
    quote: str
    exchange: str
    market_type: str = "spot"  # "spot", "margin", or "futures_perp"
    active: bool = True
    last_price: float | None = None
    volume_24h: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderResult:
    ok: bool
    order_id: str = ""
    exchange: str = ""
    symbol: str = ""
    side: str = ""
    filled_qty: float = 0.0
    avg_price: float = 0.0
    fee: float = 0.0
    status: str = "rejected"
    message: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class PositionInfo:
    position_id: str
    symbol: str
    market_type: str
    side: str  # "long" or "short"
    margin_mode: str
    leverage: float
    quantity: float
    entry_price: float
    mark_price: float
    collateral: float
    liquidation_price: float
    unrealized_pnl: float
    realized_pnl: float = 0.0
    stop_loss: float | None = None
    take_profits: list[dict[str, float]] = field(default_factory=list)


@dataclass
class WalletBalance:
    asset: str
    free: float
    locked: float = 0.0
    wallet_type: str = "spot"  # "spot" or "margin"


class ExecutionAdapter(ABC):
    """Unified async interface implemented by PaperBroker, NobitexAdapter, and CCXTAdapter."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
        ...

    @abstractmethod
    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        ...

    @abstractmethod
    async def fetch_balances(self) -> list[WalletBalance]:
        ...

    @abstractmethod
    async def fetch_open_positions(self) -> list[PositionInfo]:
        ...

    @abstractmethod
    async def execute_signal(self, signal: UnifiedSignal) -> OrderResult:
        ...

    @abstractmethod
    async def close_position(self, position_id: str, price: float | None = None) -> OrderResult:
        ...
