"""Full native Nobitex Exchange Adapter (Spot + Margin Long/Short + Ed25519 + Token + Centrifugo WS)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any
from urllib.parse import urlencode

import httpx
import pandas as pd
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from core.config_schema import NobitexAccountConfig
from core.execution.base import ExecutionAdapter, MarketPairInfo, OrderResult, PositionInfo, WalletBalance
from core.models.signal import MarketType, SignalAction, UnifiedSignal
from core.vault import SecretVault

NOBITEX_MAINNET_REST = "https://apiv2.nobitex.ir"
NOBITEX_TESTNET_REST = "https://testnetapiv2.nobitex.ir"
NOBITEX_MAINNET_WS = "wss://ws.nobitex.ir/connection/websocket"
NOBITEX_TESTNET_WS = "wss://ws.testnet.nobitex.ir/connection/websocket"

UDF_RESOLUTION_MAP: dict[str, str] = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "3h": "180",
    "4h": "240",
    "6h": "360",
    "12h": "720",
    "1d": "D",
    "1w": "W",
}


class NobitexReadOnlyError(PermissionError):
    """Raised when attempting an order/transfer mutation while read_only=True."""


def rls_to_irt(amount_rls: float) -> float:
    """Convert Iranian Rials (RLS) to Tomans (IRT). 1 IRT = 10 RLS."""
    return float(amount_rls) / 10.0


def irt_to_rls(amount_irt: float) -> float:
    """Convert Tomans (IRT) to Iranian Rials (RLS). 1 IRT = 10 RLS."""
    return float(amount_irt) * 10.0


def normalize_nobitex_symbol(symbol: str) -> tuple[str, str, str]:
    """Return ``(nobitex_compact, src_currency, dst_currency)``.

    Examples:
      ``BTC/USDT`` -> ``("BTCUSDT", "btc", "usdt")``
      ``BTCIRT``   -> ``("BTCIRT", "btc", "rls")``
    """
    clean = symbol.replace("/", "").replace("-", "").upper()
    if clean.endswith("USDT"):
        base = clean[:-4]
        return f"{base}USDT", base.lower(), "usdt"
    if clean.endswith("IRT"):
        base = clean[:-3]
        return f"{base}IRT", base.lower(), "rls"
    if clean.endswith("RLS"):
        base = clean[:-3]
        return f"{base}IRT", base.lower(), "rls"
    return clean, clean.lower(), "usdt"


def load_ed25519_private_key(raw_key: str) -> Ed25519PrivateKey:
    """Load an Ed25519 private key from PEM, hex (32-byte seed), or base64/urlsafe-base64."""
    text = raw_key.strip()
    if "BEGIN PRIVATE KEY" in text:
        loaded = load_pem_private_key(text.encode("utf-8"), password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise ValueError("Provided PEM key is not an Ed25519 private key.")
        return loaded
    # Try hex (64 hex chars = 32 bytes)
    try:
        raw_bytes = bytes.fromhex(text)
        if len(raw_bytes) == 32:
            return Ed25519PrivateKey.from_private_bytes(raw_bytes)
    except ValueError:
        pass
    # Try base64 / urlsafe_base64
    padded = text + "=" * (-len(text) % 4)
    for decoder in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            raw_bytes = decoder(padded.encode("ascii"))
            if len(raw_bytes) == 32:
                return Ed25519PrivateKey.from_private_bytes(raw_bytes)
        except Exception:
            continue
    raise ValueError("Unsupported Ed25519 private key format (expected PEM, 32-byte hex, or base64).")


def sign_nobitex_ed25519(
    private_key: Ed25519PrivateKey,
    timestamp: int | str,
    method: str,
    full_path_with_query: str,
    raw_body_bytes: bytes = b"",
) -> str:
    """Sign a Nobitex authenticated request per apidocs.nobitex.ir Ed25519 specification.

    ``message = f"{timestamp}{METHOD.upper()}{full_path_with_query}{raw_body_bytes}"``
    ``signature = urlsafe_b64encode(ed25519_sign(message))``
    """
    prefix = f"{timestamp}{method.upper()}{full_path_with_query}".encode("utf-8")
    message = prefix + raw_body_bytes
    sig_bytes = private_key.sign(message)
    return base64.urlsafe_b64encode(sig_bytes).decode("ascii")


class NobitexAdapter(ExecutionAdapter):
    """Complete native Nobitex REST + Centrifugo WebSocket adapter."""

    def __init__(
        self,
        config: NobitexAccountConfig,
        vault: SecretVault | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 3,
    ) -> None:
        self.config = config
        self.vault = vault
        self._transport = transport
        self.max_retries = max_retries

    @property
    def name(self) -> str:
        return f"nobitex:{self.config.environment}"

    @property
    def rest_base_url(self) -> str:
        if self.config.environment == "custom" and self.config.custom_rest_url:
            return self.config.custom_rest_url.rstrip("/")
        if self.config.environment == "testnet":
            return NOBITEX_TESTNET_REST
        return NOBITEX_MAINNET_REST

    @property
    def ws_url(self) -> str:
        if self.config.environment == "custom" and self.config.custom_ws_url:
            return self.config.custom_ws_url
        if self.config.environment == "testnet":
            return NOBITEX_TESTNET_WS
        return NOBITEX_MAINNET_WS

    def _get_secret(self, key: str) -> str:
        if self.vault and self.vault.is_unlocked and key:
            return self.vault.get_secret(key, "") or ""
        return ""

    def _build_auth_headers(
        self,
        method: str,
        full_path_with_query: str,
        raw_body_bytes: bytes = b"",
        timestamp: int | None = None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        mode = self.config.auth_mode
        if mode == "token":
            token = self._get_secret(self.config.token_secret_key)
            if token:
                headers["Authorization"] = f"Token {token}"
        elif mode == "ed25519":
            pub_key = self._get_secret(self.config.public_key_secret_key)
            priv_raw = self._get_secret(self.config.private_key_secret_key)
            if pub_key and priv_raw:
                ts = str(int(timestamp if timestamp is not None else time.time()))
                priv_key = load_ed25519_private_key(priv_raw)
                sig = sign_nobitex_ed25519(priv_key, ts, method, full_path_with_query, raw_body_bytes)
                headers["Nobitex-Key"] = pub_key
                headers["Nobitex-Signature"] = sig
                headers["Nobitex-Timestamp"] = ts
        return headers

    def _require_writable(self) -> None:
        if self.config.read_only:
            raise NobitexReadOnlyError("Nobitex adapter is in Read-Only mode; mutations are blocked.")

    async def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        authenticated: bool = False,
    ) -> dict[str, Any]:
        query_str = f"?{urlencode(params)}" if params else ""
        full_path = f"{path}{query_str}"
        raw_body = json.dumps(json_body, separators=(",", ":")).encode("utf-8") if json_body is not None else b""
        url = f"{self.rest_base_url}{full_path}"

        client_kwargs: dict[str, Any] = {"timeout": 20.0}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        elif self.config.proxy_url:
            client_kwargs["proxy"] = self.config.proxy_url

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            headers = (
                self._build_auth_headers(method, full_path, raw_body)
                if authenticated
                else {"Content-Type": "application/json"}
            )
            try:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    resp = await client.request(
                        method=method.upper(),
                        url=url,
                        headers=headers,
                        content=raw_body if json_body is not None else None,
                    )
                data = resp.json() if resp.content else {}
                # Handle Nobitex rate-limit backoff payloads
                is_throttled = resp.status_code == 429 or (
                    isinstance(data, dict)
                    and data.get("status") == "failed"
                    and str(data.get("code", "")).lower() in {"throttled", "rate_limit", "too_many_requests"}
                )
                if is_throttled and attempt < self.max_retries - 1:
                    backoff = float(
                        data.get("backOff")
                        or data.get("retry_after")
                        or resp.headers.get("Retry-After")
                        or (0.5 * (2**attempt))
                    )
                    await asyncio.sleep(min(backoff, 5.0))
                    continue
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"Nobitex HTTP {resp.status_code}: {data}",
                        request=resp.request,
                        response=resp,
                    )
                return data
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                raise
        assert last_err is not None
        raise last_err

    # ---- Public Market Data ----

    def get_supported_timeframes(self) -> list[str]:
        """Return timeframes supported by Nobitex UDF history endpoint."""
        return list(UDF_RESOLUTION_MAP.keys())

    async def fetch_available_pairs(self, include_margin: bool = True) -> list[MarketPairInfo]:
        """Fetch live tradable pairs directly from Nobitex /market/stats (and optional /margin/markets/list)."""
        res = await self.get_market_stats()
        stats = res.get("stats") or {}
        margin_keys: set[str] = set()
        if include_margin:
            try:
                m_res = await self.list_margin_markets()
                for m_sym in (m_res.get("markets") or {}).keys():
                    margin_keys.add(str(m_sym).upper())
            except Exception:
                pass

        out: list[MarketPairInfo] = []
        for pair_key, info in stats.items():
            if not isinstance(info, dict) or "-" not in str(pair_key):
                continue
            if info.get("isClosed") is True:
                continue
            src, dst = str(pair_key).lower().split("-", 1)
            base = src.upper()
            if dst == "usdt":
                symbol = f"{base}/USDT"
                quote = "USDT"
                compact = f"{base}USDT"
            elif dst in {"rls", "irt"}:
                symbol = f"{base}IRT"
                quote = "IRT"
                compact = f"{base}IRT"
            else:
                symbol = f"{base}/{dst.upper()}"
                quote = dst.upper()
                compact = f"{base}{dst.upper()}"

            latest_raw = info.get("latest")
            try:
                last_price = float(latest_raw) if latest_raw not in (None, "") else None
            except (TypeError, ValueError):
                last_price = None
            if last_price is not None and dst == "rls" and self.config.display_rial_unit == "IRT":
                last_price = rls_to_irt(last_price)

            vol_raw = info.get("volumeSrc")
            try:
                vol_24h = float(vol_raw) if vol_raw not in (None, "") else None
            except (TypeError, ValueError):
                vol_24h = None

            is_margin = compact in margin_keys
            out.append(
                MarketPairInfo(
                    symbol=symbol,
                    base=base,
                    quote=quote,
                    exchange=self.name,
                    market_type=MarketType.MARGIN.value if is_margin else MarketType.SPOT.value,
                    active=True,
                    last_price=last_price,
                    volume_24h=vol_24h,
                    raw={"pair_key": pair_key, "margin_supported": is_margin},
                )
            )
        out.sort(key=lambda item: item.symbol)
        return out

    async def get_market_stats(self, src_currency: str | None = None, dst_currency: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if src_currency:
            params["srcCurrency"] = src_currency.lower()
        if dst_currency:
            params["dstCurrency"] = dst_currency.lower()
        return await self._request("GET", "/market/stats", params=params or None, authenticated=False)

    async def get_orderbook(self, symbol: str = "all") -> dict[str, Any]:
        if symbol.lower() == "all":
            return await self._request("GET", "/v3/orderbook/all", authenticated=False)
        compact, _, _ = normalize_nobitex_symbol(symbol)
        return await self._request("GET", f"/v3/orderbook/{compact}", authenticated=False)

    async def get_depth(self, symbol: str) -> dict[str, Any]:
        compact, _, _ = normalize_nobitex_symbol(symbol)
        return await self._request("GET", f"/v2/depth/{compact}", authenticated=False)

    async def get_trades(self, symbol: str) -> dict[str, Any]:
        compact, _, _ = normalize_nobitex_symbol(symbol)
        return await self._request("GET", f"/v2/trades/{compact}", authenticated=False)

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
        compact, _, _ = normalize_nobitex_symbol(symbol)
        resolution = UDF_RESOLUTION_MAP.get(timeframe.lower(), "60")
        now_ts = int(time.time())
        sec_map = {"1": 60, "5": 300, "15": 900, "30": 1800, "60": 3600, "240": 14400, "D": 86400, "W": 604800}
        step = sec_map.get(resolution, 3600)
        from_ts = now_ts - step * max(10, limit)
        data = await self._request(
            "GET",
            "/market/udf/history",
            params={"symbol": compact, "resolution": resolution, "from": from_ts, "to": now_ts},
            authenticated=False,
        )
        if data.get("s") != "ok":
            return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(
            {
                "open_time": pd.to_datetime(data.get("t", []), unit="s", utc=True),
                "open": [float(x) for x in data.get("o", [])],
                "high": [float(x) for x in data.get("h", [])],
                "low": [float(x) for x in data.get("l", [])],
                "close": [float(x) for x in data.get("c", [])],
                "volume": [float(x) for x in data.get("v", [])],
            }
        )
        return df.tail(limit).reset_index(drop=True)

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        _, src, dst = normalize_nobitex_symbol(symbol)
        res = await self.get_market_stats(src_currency=src, dst_currency=dst)
        stats = res.get("stats", {}).get(f"{src}-{dst}", {})
        latest = float(stats.get("latest", 0.0) or 0.0)
        return {
            "symbol": symbol,
            "last": latest,
            "bid": float(stats.get("bestBuy", latest) or latest),
            "ask": float(stats.get("bestSell", latest) or latest),
            "volume_24h": float(stats.get("volumeSrc", 0.0) or 0.0),
            "unit": "RLS" if dst == "rls" else "USDT",
            "display_price": rls_to_irt(latest) if (dst == "rls" and self.config.display_rial_unit == "IRT") else latest,
            "display_unit": self.config.display_rial_unit if dst == "rls" else "USDT",
        }

    # ---- Wallets & Account ----

    async def fetch_balances(self) -> list[WalletBalance]:
        data = await self._request("POST", "/v2/wallets", json_body={}, authenticated=True)
        wallets = data.get("wallets", {})
        out: list[WalletBalance] = []
        if isinstance(wallets, dict):
            for currency, info in wallets.items():
                free = float(info.get("balance", 0.0) or 0.0)
                blocked = float(info.get("blockedBalance", 0.0) or 0.0)
                out.append(WalletBalance(asset=currency.upper(), free=free, locked=blocked, wallet_type="spot"))
        return out

    async def get_wallet_balance(self, currency: str) -> dict[str, Any]:
        return await self._request("POST", "/users/wallets/balance", json_body={"currency": currency.lower()}, authenticated=True)

    async def transfer_wallet(self, currency: str, amount: float, src_type: str = "spot", dst_type: str = "margin") -> dict[str, Any]:
        self._require_writable()
        return await self._request(
            "POST",
            "/wallets/transfer",
            json_body={"currency": currency.lower(), "amount": str(amount), "src": src_type, "dst": dst_type},
            authenticated=True,
        )

    # ---- Spot Orders ----

    async def add_spot_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        price: float | None = None,
        execution: str = "limit",
        stop_price: float | None = None,
        stop_limit_price: float | None = None,
    ) -> dict[str, Any]:
        self._require_writable()
        _, src, dst = normalize_nobitex_symbol(symbol)
        payload: dict[str, Any] = {
            "type": side.lower(),  # buy | sell
            "srcCurrency": src,
            "dstCurrency": dst,
            "amount": str(amount),
            "execution": execution,  # limit | market | stop_market | stop_limit | oco
        }
        if price is not None:
            payload["price"] = str(price)
        if stop_price is not None:
            payload["stopPrice"] = str(stop_price)
        if stop_limit_price is not None:
            payload["stopLimitPrice"] = str(stop_limit_price)
        return await self._request("POST", "/market/orders/add", json_body=payload, authenticated=True)

    async def get_order_status(self, order_id: int | str) -> dict[str, Any]:
        return await self._request("POST", "/market/orders/status", json_body={"id": order_id}, authenticated=True)

    async def list_orders(self, trade_type: str = "spot", status: str = "open") -> dict[str, Any]:
        return await self._request(
            "GET",
            "/market/orders/list",
            params={"tradeType": trade_type, "status": status},
            authenticated=True,
        )

    async def cancel_order(self, order_id: int | str) -> dict[str, Any]:
        self._require_writable()
        return await self._request(
            "POST",
            "/market/orders/update-status",
            json_body={"order": order_id, "status": "canceled"},
            authenticated=True,
        )

    async def cancel_old_orders(self, symbol: str, hours: float = 1.0) -> dict[str, Any]:
        self._require_writable()
        _, src, dst = normalize_nobitex_symbol(symbol)
        return await self._request(
            "POST",
            "/market/orders/cancel-old",
            json_body={"srcCurrency": src, "dstCurrency": dst, "hours": hours},
            authenticated=True,
        )

    # ---- Margin Trading (Long & Short) ----

    async def list_margin_markets(self) -> dict[str, Any]:
        return await self._request("GET", "/margin/markets/list", authenticated=False)

    async def get_margin_delegation_limit(self, currency: str) -> dict[str, Any]:
        return await self._request(
            "GET",
            "/margin/delegation-limit",
            params={"currency": currency.lower()},
            authenticated=True,
        )

    async def add_margin_order(
        self,
        symbol: str,
        side: str,  # "buy" (long) or "sell" (short)
        amount: float,
        price: float | None = None,
        execution: str = "limit",
        leverage: float = 1.0,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> dict[str, Any]:
        self._require_writable()
        _, src, dst = normalize_nobitex_symbol(symbol)
        payload: dict[str, Any] = {
            "side": side.lower(),
            "srcCurrency": src,
            "dstCurrency": dst,
            "amount": str(amount),
            "execution": execution,
            "leverage": str(leverage),
        }
        if price is not None:
            payload["price"] = str(price)
        if stop_loss is not None:
            payload["stopLossPrice"] = str(stop_loss)
        if take_profit is not None:
            payload["takeProfitPrice"] = str(take_profit)
        return await self._request("POST", "/margin/orders/add", json_body=payload, authenticated=True)

    async def list_margin_positions(self, status: str = "active") -> dict[str, Any]:
        return await self._request("GET", "/positions/list", params={"status": status}, authenticated=True)

    async def close_margin_position(
        self,
        position_id: int | str,
        amount: float,
        price: float | None = None,
        execution: str = "market",
    ) -> dict[str, Any]:
        self._require_writable()
        payload: dict[str, Any] = {"amount": str(amount), "execution": execution}
        if price is not None:
            payload["price"] = str(price)
        return await self._request("POST", f"/positions/{position_id}/close", json_body=payload, authenticated=True)

    async def edit_margin_collateral(self, position_id: int | str, collateral: float) -> dict[str, Any]:
        self._require_writable()
        return await self._request(
            "POST",
            f"/positions/{position_id}/edit-collateral",
            json_body={"collateral": str(collateral)},
            authenticated=True,
        )

    # ---- ExecutionAdapter Interface ----

    async def fetch_open_positions(self) -> list[PositionInfo]:
        data = await self.list_margin_positions(status="active")
        out: list[PositionInfo] = []
        for p in data.get("positions", []):
            out.append(
                PositionInfo(
                    position_id=str(p.get("id", "")),
                    symbol=f"{str(p.get('srcCurrency', '')).upper()}{str(p.get('dstCurrency', '')).upper()}",
                    market_type=MarketType.MARGIN.value,
                    side="long" if p.get("side") == "buy" else "short",
                    margin_mode="isolated",
                    leverage=float(p.get("leverage", 1.0) or 1.0),
                    quantity=float(p.get("liability", 0.0) or 0.0),
                    entry_price=float(p.get("entryPrice", 0.0) or 0.0),
                    mark_price=float(p.get("markPrice", 0.0) or 0.0),
                    collateral=float(p.get("collateral", 0.0) or 0.0),
                    liquidation_price=float(p.get("liquidationPrice", 0.0) or 0.0),
                    unrealized_pnl=float(p.get("unrealizedPNL", 0.0) or 0.0),
                )
            )
        return out

    async def execute_signal(self, signal: UnifiedSignal) -> OrderResult:
        self._require_writable()
        qty = signal.sizing.computed_quantity or 0.0
        if qty <= 0 and signal.sizing.computed_notional:
            qty = signal.sizing.computed_notional / signal.entry_price
        if qty <= 0:
            return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message="Zero quantity")

        if signal.market_type == MarketType.SPOT:
            side = "buy" if signal.action == SignalAction.BUY_SPOT else "sell"
            res = await self.add_spot_order(
                symbol=signal.symbol,
                side=side,
                amount=qty,
                price=signal.entry_price if signal.order_type != "market" else None,
                execution=signal.order_type,
            )
            order = res.get("order", {})
            return OrderResult(
                ok=res.get("status") == "ok",
                order_id=str(order.get("id", "")),
                exchange=self.name,
                symbol=signal.symbol,
                side=side,
                filled_qty=qty,
                avg_price=signal.entry_price,
                status=str(order.get("status", res.get("status", "unknown"))),
                raw=res,
            )

        # Margin Long / Short
        side = "buy" if signal.action == SignalAction.OPEN_LONG else "sell"
        lev = signal.futures_or_margin.leverage if signal.futures_or_margin else 1.0
        tp = signal.take_profits[0].price if signal.take_profits else None
        res = await self.add_margin_order(
            symbol=signal.symbol,
            side=side,
            amount=qty,
            price=signal.entry_price if signal.order_type != "market" else None,
            execution=signal.order_type,
            leverage=lev,
            stop_loss=signal.stop_loss,
            take_profit=tp,
        )
        order = res.get("order", {})
        return OrderResult(
            ok=res.get("status") == "ok",
            order_id=str(order.get("id", "")),
            exchange=self.name,
            symbol=signal.symbol,
            side=side,
            filled_qty=qty,
            avg_price=signal.entry_price,
            status=str(order.get("status", res.get("status", "unknown"))),
            raw=res,
        )

    async def close_position(self, position_id: str, price: float | None = None) -> OrderResult:
        self._require_writable()
        res = await self.close_margin_position(position_id=position_id, amount=0.0, price=price, execution="market")
        return OrderResult(
            ok=res.get("status") == "ok",
            order_id=str(position_id),
            exchange=self.name,
            status=str(res.get("status", "unknown")),
            raw=res,
        )

    async def test_connection(self) -> dict[str, Any]:
        """Verify public connectivity (and private auth if configured)."""
        t0 = time.perf_counter()
        stats = await self.get_market_stats("btc", "usdt")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        auth_ok: bool | None = None
        if self.config.auth_mode in {"token", "ed25519"}:
            try:
                await self.fetch_balances()
                auth_ok = True
            except Exception:
                auth_ok = False
        return {
            "ok": stats.get("status") == "ok",
            "environment": self.config.environment,
            "rest_url": self.rest_base_url,
            "latency_ms": round(latency_ms, 1),
            "auth_mode": self.config.auth_mode,
            "auth_ok": auth_ok,
        }
