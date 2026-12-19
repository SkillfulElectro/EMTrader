"""Realistic Paper Trading & Shadow A/B Broker with Spot, Futures, and Margin simulation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from core.database import Database
from core.execution.base import ExecutionAdapter, OrderResult, PositionInfo, WalletBalance
from core.models.signal import MarketType, SignalAction, UnifiedSignal


def split_symbol(symbol: str) -> tuple[str, str]:
    """Split symbols like BTC/USDT, BTC/USDT:USDT, BTCUSDT, BTCIRT into (base, quote)."""
    clean = symbol.split(":")[0].upper()
    if "/" in clean:
        base, quote = clean.split("/", 1)
        return base, quote
    for quote in ("USDT", "IRT", "RLS", "USDC", "USD", "BTC", "ETH"):
        if clean.endswith(quote) and len(clean) > len(quote):
            return clean[: -len(quote)], quote
    return clean, "USDT"


def compute_liquidation_price(
    side: str,
    entry_price: float,
    leverage: float,
    mmr: float = 0.005,
    net_funding_and_fees: float = 0.0,
    quantity: float = 1.0,
    extra_cross_collateral: float = 0.0,
) -> float:
    """Compute mark-price liquidation level for Isolated or Cross margin.

    Isolated formulas:
      Long Liq  = Entry * (1 - 1/Leverage + MMR) + (fees_and_funding - extra_collat) / qty
      Short Liq = Entry * (1 + 1/Leverage - MMR) - (fees_and_funding - extra_collat) / qty
    """
    lev = max(1.0, float(leverage))
    qty = max(1e-12, float(quantity))
    adj_per_unit = (net_funding_and_fees - extra_cross_collateral) / qty
    if side.lower() == "long":
        liq = entry_price * (1.0 - (1.0 / lev) + mmr) + adj_per_unit
        return max(0.0, float(liq))
    liq = entry_price * (1.0 + (1.0 / lev) - mmr) - adj_per_unit
    return max(0.0, float(liq))


class PaperBroker(ExecutionAdapter):
    """SQLite-persisted Paper Broker supporting Spot, Perpetual Futures, Margin, and Shadow A/B."""

    def __init__(
        self,
        db: Database,
        account_id: str = "control",
        initial_balances: dict[str, float] | None = None,
        maker_fee_bps: float = 10.0,
        taker_fee_bps: float = 15.0,
        slippage_bps: float = 5.0,
        mmr: float = 0.005,
    ) -> None:
        self.db = db
        self.account_id = account_id
        self.initial_balances = initial_balances or {"USDT": 10_000.0, "IRT": 500_000_000.0}
        self.maker_fee_bps = maker_fee_bps
        self.taker_fee_bps = taker_fee_bps
        self.slippage_bps = slippage_bps
        self.mmr = mmr
        self._last_prices: dict[str, float] = {}

    @property
    def name(self) -> str:
        return f"paper:{self.account_id}"

    async def initialize_wallet(self, reset: bool = False) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        if reset:
            await self.db.conn.execute("DELETE FROM paper_spot_balances WHERE account_id = ?", (self.account_id,))
            await self.db.conn.execute("DELETE FROM paper_positions WHERE account_id = ?", (self.account_id,))
            await self.db.conn.execute("DELETE FROM paper_trades WHERE account_id = ?", (self.account_id,))
            await self.db.conn.commit()

        cur = await self.db.conn.execute(
            "SELECT COUNT(*) AS cnt FROM paper_spot_balances WHERE account_id = ?",
            (self.account_id,),
        )
        row = await cur.fetchone()
        if not row or int(row["cnt"]) == 0:
            for asset, amount in self.initial_balances.items():
                await self.db.conn.execute(
                    """
                    INSERT OR REPLACE INTO paper_spot_balances (account_id, asset, free, locked, updated_at)
                    VALUES (?, ?, ?, 0.0, ?)
                    """,
                    (self.account_id, asset.upper(), float(amount), ts),
                )
            await self.db.conn.commit()

    async def _get_balance(self, asset: str) -> float:
        cur = await self.db.conn.execute(
            "SELECT free FROM paper_spot_balances WHERE account_id = ? AND asset = ?",
            (self.account_id, asset.upper()),
        )
        row = await cur.fetchone()
        return float(row["free"]) if row else 0.0

    async def _set_balance(self, asset: str, free: float) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        await self.db.conn.execute(
            """
            INSERT INTO paper_spot_balances (account_id, asset, free, locked, updated_at)
            VALUES (?, ?, ?, 0.0, ?)
            ON CONFLICT(account_id, asset) DO UPDATE SET free = excluded.free, updated_at = excluded.updated_at
            """,
            (self.account_id, asset.upper(), float(free), ts),
        )

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"])

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        price = self._last_prices.get(symbol, 0.0)
        return {"symbol": symbol, "last": price, "bid": price, "ask": price}

    async def fetch_balances(self) -> list[WalletBalance]:
        cur = await self.db.conn.execute(
            "SELECT asset, free, locked FROM paper_spot_balances WHERE account_id = ? ORDER BY asset",
            (self.account_id,),
        )
        rows = await cur.fetchall()
        return [WalletBalance(asset=r["asset"], free=float(r["free"]), locked=float(r["locked"])) for r in rows]

    async def fetch_open_positions(self) -> list[PositionInfo]:
        cur = await self.db.conn.execute(
            "SELECT * FROM paper_positions WHERE account_id = ? AND status = 'open' ORDER BY opened_at DESC",
            (self.account_id,),
        )
        rows = await cur.fetchall()
        out: list[PositionInfo] = []
        for r in rows:
            mark = self._last_prices.get(r["symbol"], float(r["mark_price"]))
            upnl = self._calc_unrealized_pnl(r["side"], float(r["entry_price"]), mark, float(r["quantity"]))
            out.append(
                PositionInfo(
                    position_id=r["position_id"],
                    symbol=r["symbol"],
                    market_type=r["market_type"],
                    side=r["side"],
                    margin_mode=r["margin_mode"],
                    leverage=float(r["leverage"]),
                    quantity=float(r["quantity"]),
                    entry_price=float(r["entry_price"]),
                    mark_price=mark,
                    collateral=float(r["collateral"]),
                    liquidation_price=float(r["liquidation_price"]),
                    unrealized_pnl=upnl,
                    realized_pnl=float(r["realized_pnl"]),
                    stop_loss=r["stop_loss"],
                    take_profits=json.loads(r["take_profits_json"] or "[]"),
                )
            )
        return out

    @staticmethod
    def _calc_unrealized_pnl(side: str, entry_price: float, mark_price: float, quantity: float) -> float:
        if side == "long":
            return (mark_price - entry_price) * quantity
        return (entry_price - mark_price) * quantity

    def _apply_slippage(self, price: float, is_buy: bool, order_type: str) -> float:
        if order_type == "limit":
            return price
        slip = self.slippage_bps / 10_000.0
        return price * (1.0 + slip) if is_buy else price * (1.0 - slip)

    def _fee_rate(self, order_type: str) -> float:
        return (self.maker_fee_bps if order_type == "limit" else self.taker_fee_bps) / 10_000.0

    async def execute_signal(self, signal: UnifiedSignal) -> OrderResult:
        await self.initialize_wallet(reset=False)
        base, quote = split_symbol(signal.symbol)
        self._last_prices[signal.symbol] = signal.entry_price

        if signal.action == SignalAction.HOLD:
            return OrderResult(ok=True, exchange=self.name, symbol=signal.symbol, status="ignored", message="HOLD")

        if signal.action == SignalAction.BUY_SPOT:
            fill_price = self._apply_slippage(signal.entry_price, is_buy=True, order_type=signal.order_type)
            fee_rate = self._fee_rate(signal.order_type)
            quote_bal = await self._get_balance(quote)
            target_notional = signal.sizing.computed_notional or (
                signal.sizing.fixed_quote_amount or quote_bal * (signal.sizing.risk_pct / 100.0)
            )
            notional = min(target_notional, quote_bal / (1.0 + fee_rate))
            if notional <= 0:
                return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message=f"Insufficient {quote} balance")

            qty = notional / fill_price
            fee = notional * fee_rate
            await self._set_balance(quote, quote_bal - notional - fee)
            base_bal = await self._get_balance(base)
            await self._set_balance(base, base_bal + qty)
            trade_id = await self._record_trade(signal.symbol, "spot", "buy", qty, fill_price, fee, 0.0, "spot_buy")
            await self.db.conn.commit()
            return OrderResult(
                ok=True,
                order_id=trade_id,
                exchange=self.name,
                symbol=signal.symbol,
                side="buy",
                filled_qty=qty,
                avg_price=fill_price,
                fee=fee,
                status="filled",
            )

        if signal.action == SignalAction.SELL_SPOT:
            fill_price = self._apply_slippage(signal.entry_price, is_buy=False, order_type=signal.order_type)
            fee_rate = self._fee_rate(signal.order_type)
            base_bal = await self._get_balance(base)
            qty = min(base_bal, signal.sizing.computed_quantity or base_bal)
            if qty <= 0:
                return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message=f"Insufficient {base} balance")
            notional = qty * fill_price
            fee = notional * fee_rate
            await self._set_balance(base, base_bal - qty)
            quote_bal = await self._get_balance(quote)
            await self._set_balance(quote, quote_bal + notional - fee)
            trade_id = await self._record_trade(signal.symbol, "spot", "sell", qty, fill_price, fee, 0.0, "spot_sell")
            await self.db.conn.commit()
            return OrderResult(
                ok=True,
                order_id=trade_id,
                exchange=self.name,
                symbol=signal.symbol,
                side="sell",
                filled_qty=qty,
                avg_price=fill_price,
                fee=fee,
                status="filled",
            )

        if signal.action in {SignalAction.OPEN_LONG, SignalAction.OPEN_SHORT}:
            side = "long" if signal.action == SignalAction.OPEN_LONG else "short"
            is_buy = side == "long"
            spec = signal.futures_or_margin
            leverage = spec.leverage if spec else 1.0
            margin_mode = spec.margin_mode if spec else "isolated"

            fill_price = self._apply_slippage(signal.entry_price, is_buy=is_buy, order_type=signal.order_type)
            fee_rate = self._fee_rate(signal.order_type)
            quote_bal = await self._get_balance(quote)

            target_notional = signal.sizing.computed_notional or (
                signal.sizing.fixed_quote_amount or quote_bal * (signal.sizing.risk_pct / 100.0) * leverage
            )
            required_margin = target_notional / leverage
            fee = target_notional * fee_rate
            if required_margin + fee > quote_bal:
                return OrderResult(
                    ok=False,
                    exchange=self.name,
                    symbol=signal.symbol,
                    message=f"Insufficient {quote} collateral ({quote_bal:.2f} < {required_margin + fee:.2f})",
                )

            qty = target_notional / fill_price
            extra_cross = (quote_bal - required_margin - fee) if margin_mode == "cross" else 0.0
            liq_price = compute_liquidation_price(
                side=side,
                entry_price=fill_price,
                leverage=leverage,
                mmr=self.mmr,
                net_funding_and_fees=fee,
                quantity=qty,
                extra_cross_collateral=extra_cross,
            )

            await self._set_balance(quote, quote_bal - required_margin - fee)
            pos_id = f"pos_{uuid.uuid4().hex[:12]}"
            ts = datetime.now(timezone.utc).isoformat()
            tps = [{"price": tp.price, "close_pct": tp.close_pct} for tp in signal.take_profits]
            await self.db.conn.execute(
                """
                INSERT INTO paper_positions
                (position_id, account_id, symbol, market_type, side, margin_mode, leverage, quantity,
                 entry_price, mark_price, collateral, mmr, liquidation_price, stop_loss, take_profits_json,
                 fees_paid, status, opened_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    pos_id,
                    self.account_id,
                    signal.symbol,
                    signal.market_type.value,
                    side,
                    margin_mode,
                    leverage,
                    qty,
                    fill_price,
                    fill_price,
                    required_margin,
                    self.mmr,
                    liq_price,
                    signal.stop_loss,
                    json.dumps(tps),
                    fee,
                    ts,
                ),
            )
            await self._record_trade(signal.symbol, signal.market_type.value, side, qty, fill_price, fee, 0.0, f"open_{side}")
            await self.db.conn.commit()
            return OrderResult(
                ok=True,
                order_id=pos_id,
                exchange=self.name,
                symbol=signal.symbol,
                side=side,
                filled_qty=qty,
                avg_price=fill_price,
                fee=fee,
                status="filled",
                raw={"liquidation_price": liq_price, "collateral": required_margin},
            )

        if signal.action in {SignalAction.CLOSE_LONG, SignalAction.CLOSE_SHORT}:
            target_side = "long" if signal.action == SignalAction.CLOSE_LONG else "short"
            cur = await self.db.conn.execute(
                "SELECT position_id FROM paper_positions WHERE account_id = ? AND symbol = ? AND side = ? AND status = 'open'",
                (self.account_id, signal.symbol, target_side),
            )
            row = await cur.fetchone()
            if not row:
                return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message="No matching open position")
            return await self.close_position(row["position_id"], price=signal.entry_price)

        return OrderResult(ok=False, exchange=self.name, symbol=signal.symbol, message=f"Unsupported action {signal.action}")

    async def close_position(
        self,
        position_id: str,
        price: float | None = None,
        reason: str = "manual_close",
    ) -> OrderResult:
        cur = await self.db.conn.execute(
            "SELECT * FROM paper_positions WHERE account_id = ? AND position_id = ? AND status = 'open'",
            (self.account_id, position_id),
        )
        row = await cur.fetchone()
        if not row:
            return OrderResult(ok=False, exchange=self.name, message=f"Position {position_id} not found")

        _, quote = split_symbol(row["symbol"])
        exit_ref = price if price is not None else self._last_prices.get(row["symbol"], float(row["mark_price"]))
        is_buy_to_close = row["side"] == "short"
        fill_price = (
            exit_ref
            if reason in {"liquidation", "stop_loss", "take_profit"}
            else self._apply_slippage(exit_ref, is_buy=is_buy_to_close, order_type="market")
        )
        qty = float(row["quantity"])
        fee = qty * fill_price * self._fee_rate("market")
        gross_pnl = self._calc_unrealized_pnl(row["side"], float(row["entry_price"]), fill_price, qty)
        net_pnl = gross_pnl - fee - float(row["funding_paid"])

        returned_collateral = max(0.0, float(row["collateral"]) + net_pnl)
        if reason == "liquidation":
            returned_collateral = 0.0
            net_pnl = -float(row["collateral"])

        quote_bal = await self._get_balance(quote)
        await self._set_balance(quote, quote_bal + returned_collateral)

        ts = datetime.now(timezone.utc).isoformat()
        await self.db.conn.execute(
            """
            UPDATE paper_positions
            SET mark_price = ?, realized_pnl = ?, fees_paid = fees_paid + ?, status = ?, closed_at = ?
            WHERE position_id = ?
            """,
            (fill_price, net_pnl, fee, "liquidated" if reason == "liquidation" else "closed", ts, position_id),
        )
        await self._record_trade(
            row["symbol"], row["market_type"], f"close_{row['side']}", qty, fill_price, fee, net_pnl, reason
        )
        await self.db.conn.commit()
        return OrderResult(
            ok=True,
            order_id=position_id,
            exchange=self.name,
            symbol=row["symbol"],
            side=f"close_{row['side']}",
            filled_qty=qty,
            avg_price=fill_price,
            fee=fee,
            status="liquidated" if reason == "liquidation" else "closed",
            message=reason,
            raw={"realized_pnl": net_pnl},
        )

    async def apply_funding(self, symbol: str, funding_rate: float, mark_price: float) -> float:
        """Apply perpetual funding payment (or Nobitex margin borrow fee) to open positions.

        Positive ``funding_rate`` means longs pay shorts; negative means shorts pay longs.
        Updates liquidation price dynamically.
        """
        cur = await self.db.conn.execute(
            "SELECT * FROM paper_positions WHERE account_id = ? AND symbol = ? AND status = 'open'",
            (self.account_id, symbol),
        )
        rows = await cur.fetchall()
        total_paid = 0.0
        for row in rows:
            notional = float(row["quantity"]) * mark_price
            payment = notional * funding_rate if row["side"] == "long" else -notional * funding_rate
            new_funding_paid = float(row["funding_paid"]) + payment
            new_liq = compute_liquidation_price(
                side=row["side"],
                entry_price=float(row["entry_price"]),
                leverage=float(row["leverage"]),
                mmr=float(row["mmr"]),
                net_funding_and_fees=float(row["fees_paid"]) + new_funding_paid,
                quantity=float(row["quantity"]),
            )
            await self.db.conn.execute(
                "UPDATE paper_positions SET funding_paid = ?, mark_price = ?, liquidation_price = ? WHERE position_id = ?",
                (new_funding_paid, mark_price, new_liq, row["position_id"]),
            )
            total_paid += payment
        await self.db.conn.commit()
        return total_paid

    async def process_candle(self, symbol: str, high: float, low: float, close: float) -> list[OrderResult]:
        """Evaluate liquidation, Stop Loss, and Take Profit on a new OHLC bar.

        Conservative order enforced:
          1. Liquidation check first.
          2. Stop Loss checked BEFORE Take Profit when both fall inside the same bar.
          3. Take Profit checked last.
        """
        self._last_prices[symbol] = close
        cur = await self.db.conn.execute(
            "SELECT * FROM paper_positions WHERE account_id = ? AND symbol = ? AND status = 'open'",
            (self.account_id, symbol),
        )
        rows = await cur.fetchall()
        events: list[OrderResult] = []

        for row in rows:
            pos_id = row["position_id"]
            side = row["side"]
            liq = float(row["liquidation_price"])
            sl = row["stop_loss"]
            tps = json.loads(row["take_profits_json"] or "[]")

            # 1. Liquidation
            if (side == "long" and low <= liq) or (side == "short" and high >= liq):
                events.append(await self.close_position(pos_id, price=liq, reason="liquidation"))
                continue

            # 2. Stop Loss (conservative priority over Take Profit in same candle)
            if sl is not None:
                sl_val = float(sl)
                if (side == "long" and low <= sl_val) or (side == "short" and high >= sl_val):
                    events.append(await self.close_position(pos_id, price=sl_val, reason="stop_loss"))
                    continue

            # 3. Take Profit
            if tps:
                tp_price = float(tps[0]["price"])
                if (side == "long" and high >= tp_price) or (side == "short" and low <= tp_price):
                    events.append(await self.close_position(pos_id, price=tp_price, reason="take_profit"))
                    continue

            await self.db.conn.execute(
                "UPDATE paper_positions SET mark_price = ? WHERE position_id = ?",
                (close, pos_id),
            )
        await self.db.conn.commit()
        return events

    async def compute_total_equity(self, quote_asset: str = "USDT") -> float:
        balances = await self.fetch_balances()
        total = 0.0
        for b in balances:
            if b.asset == quote_asset:
                total += b.free + b.locked
            else:
                pair = f"{b.asset}/{quote_asset}"
                alt_pair = f"{b.asset}{quote_asset}"
                px = self._last_prices.get(pair) or self._last_prices.get(alt_pair) or 0.0
                total += (b.free + b.locked) * px

        positions = await self.fetch_open_positions()
        for pos in positions:
            _, q = split_symbol(pos.symbol)
            if q == quote_asset:
                total += max(0.0, pos.collateral + pos.unrealized_pnl)
        return float(total)

    async def _record_trade(
        self,
        symbol: str,
        market_type: str,
        side: str,
        qty: float,
        price: float,
        fee: float,
        realized_pnl: float,
        reason: str,
    ) -> str:
        trade_id = f"trd_{uuid.uuid4().hex[:12]}"
        ts = datetime.now(timezone.utc).isoformat()
        await self.db.conn.execute(
            """
            INSERT INTO paper_trades
            (trade_id, account_id, symbol, market_type, side, quantity, price, fee, realized_pnl, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (trade_id, self.account_id, symbol, market_type, side, qty, price, fee, realized_pnl, reason, ts),
        )
        return trade_id
