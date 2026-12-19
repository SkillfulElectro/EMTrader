"""CCXT Execution Adapter for global Spot and Futures exchanges."""

from __future__ import annotations

from typing import Any

import ccxt.async_support as ccxt_async
import pandas as pd

from core.config_schema import CCXTAccountConfig
from core.data.mtf_router import TIMEFRAME_SECONDS
from core.execution.base import ExecutionAdapter, MarketPairInfo, OrderResult, PositionInfo, WalletBalance
from core.models.signal import MarketType, SignalAction, UnifiedSignal
from core.vault import SecretVault


class CCXTAdapter(ExecutionAdapter):
    """Async CCXT wrapper supporting Spot and Perpetual Futures with read-only & sandbox modes."""

    def __init__(self, config: CCXTAccountConfig, vault: SecretVault | None = None) -> None:
        self.config = config
        self.vault = vault
        self._client: Any | None = None

    @property
    def name(self) -> str:
        return f"ccxt:{self.config.exchange_id}"

    def _get_secret(self, key: str) -> str:
        if self.vault and self.vault.is_unlocked and key:
            return self.vault.get_secret(key, "") or ""
        return ""

    async def _get_client(self) -> Any:
        if self._client is None:
            exchange_cls = getattr(ccxt_async, self.config.exchange_id, None)
            if exchange_cls is None:
                raise ValueError(f"Unknown CCXT exchange_id: {self.config.exchange_id}")
            opts: dict[str, Any] = {
                "enableRateLimit": True,
                "options": {"defaultType": self.config.default_type},
            }
            api_key = self._get_secret(self.config.api_key_secret_key)
            secret = self._get_secret(self.config.secret_secret_key)
            password = self._get_secret(self.config.password_secret_key)
            if api_key:
                opts["apiKey"] = api_key
            if secret:
                opts["secret"] = secret
            if password:
                opts["password"] = password
            if self.config.proxy_url:
                opts["aiohttp_proxy"] = self.config.proxy_url
            self._client = exchange_cls(opts)
            if self.config.sandbox and hasattr(self._client, "set_sandbox_mode"):
                self._client.set_sandbox_mode(True)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def fetch_available_pairs(self, active_only: bool = True) -> list[MarketPairInfo]:
        """Fetch live tradable markets directly from the CCXT exchange API."""
        client = await self._get_client()
        markets = await client.load_markets()
        out: list[MarketPairInfo] = []
        for symbol, m in (markets or {}).items():
            if not isinstance(m, dict):
                continue
            is_active = bool(m.get("active", True))
            if active_only and not is_active:
                continue
            if m.get("swap") or m.get("future"):
                mtype = MarketType.FUTURES_PERP.value
            elif m.get("margin"):
                mtype = MarketType.MARGIN.value
            else:
                mtype = MarketType.SPOT.value
            out.append(
                MarketPairInfo(
                    symbol=str(m.get("symbol") or symbol),
                    base=str(m.get("base") or "").upper(),
                    quote=str(m.get("quote") or "").upper(),
                    exchange=self.name,
                    market_type=mtype,
                    active=is_active,
                    raw={
                        "id": m.get("id"),
                        "spot": bool(m.get("spot", False)),
                        "margin": bool(m.get("margin", False)),
                        "swap": bool(m.get("swap", False)),
                        "future": bool(m.get("future", False)),
                    },
                )
            )
        out.sort(key=lambda item: item.symbol)
        return out

    async def fetch_supported_timeframes(self) -> list[str]:
        """Return timeframes supported by this CCXT exchange API."""
        client = await self._get_client()
        tfs = getattr(client, "timeframes", None)
        if isinstance(tfs, dict) and tfs:
            return list(tfs.keys())
        return list(TIMEFRAME_SECONDS.keys())

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
        client = await self._get_client()
        raw = await client.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not raw:
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(raw, columns=["open_time", "open", "high", "low", "close", "volume"])
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        return df

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        client = await self._get_client()
        return await client.fetch_ticker(symbol)

    async def fetch_balances(self) -> list[WalletBalance]:
        client = await self._get_client()
        bal = await client.fetch_balance()
        out: list[WalletBalance] = []
        for asset, free_val in (bal.get("free") or {}).items():
            locked_val = float((bal.get("used") or {}).get(asset, 0.0) or 0.0)
            free_f = float(free_val or 0.0)
            if free_f > 0 or locked_val > 0:
                out.append(WalletBalance(asset=asset, free=free_f, locked=locked_val))
        return out

    async def fetch_open_positions(self) -> list[PositionInfo]:
        client = await self._get_client()
        if not client.has.get("fetchPositions"):
            return []
        positions = await client.fetch_positions()
        out: list[PositionInfo] = []
        for p in positions:
            contracts = float(p.get("contracts") or 0.0)
            if contracts <= 0:
                continue
            out.append(
                PositionInfo(
                    position_id=str(p.get("id") or p.get("symbol")),
                    symbol=str(p.get("symbol")),
                    market_type=MarketType.FUTURES_PERP.value,
                    side=str(p.get("side") or "long"),
                    margin_mode=str(p.get("marginMode") or "isolated"),
                    leverage=float(p.get("leverage") or 1.0),
                    quantity=contracts,
                    entry_price=float(p.get("entryPrice") or 0.0),
                    mark_price=float(p.get("markPrice") or 0.0),
                    collateral=float(p.get("collateral") or 0.0),
                    liquidation_price=float(p.get("liquidationPrice") or 0.0),
                    unrealized_pnl=float(p.get("unrealizedPnl") or 0.0),
                )
            )
        return out

    async def execute_signal(self, signal: UnifiedSignal) -> OrderResult:
        if self.config.read_only:
            return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message="CCXT adapter is read-only")
        client = await self._get_client()
        side = "buy" if signal.action in {SignalAction.BUY_SPOT, SignalAction.OPEN_LONG, SignalAction.CLOSE_SHORT} else "sell"
        qty = signal.sizing.computed_quantity or 0.0
        if qty <= 0:
            return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message="Zero quantity")
        params: dict[str, Any] = {}
        if signal.futures_or_margin and signal.futures_or_margin.reduce_only:
            params["reduceOnly"] = True
        order = await client.create_order(
            symbol=signal.symbol,
            type=signal.order_type,
            side=side,
            amount=qty,
            price=signal.entry_price if signal.order_type == "limit" else None,
            params=params,
        )
        return OrderResult(
            ok=True,
            order_id=str(order.get("id", "")),
            exchange=self.name,
            symbol=signal.symbol,
            side=side,
            filled_qty=float(order.get("filled") or qty),
            avg_price=float(order.get("average") or signal.entry_price),
            status=str(order.get("status") or "open"),
            raw=order,
        )

    async def close_position(self, position_id: str, price: float | None = None) -> OrderResult:
        if self.config.read_only:
            return OrderResult(ok=False, exchange=self.name, message="CCXT adapter is read-only")
        return OrderResult(ok=False, exchange=self.name, message="Use reduce_only close signal for CCXT positions.")
