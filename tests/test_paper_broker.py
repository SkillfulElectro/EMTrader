"""Tests for PaperBroker (Spot, Futures/Margin Long & Short, Liquidation, Funding, SL-before-TP)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.database import Database
from core.execution.paper_broker import PaperBroker, compute_liquidation_price
from core.models.signal import (
    FuturesOrMarginSpec,
    MarketType,
    SignalAction,
    SignalSizing,
    TakeProfitTarget,
    UnifiedSignal,
)


def test_liquidation_price_formula() -> None:
    # 10x long, MMR=0.005, no extra fees -> 100 * (1 - 0.1 + 0.005) = 90.5
    liq_long = compute_liquidation_price("long", entry_price=100.0, leverage=10.0, mmr=0.005)
    assert abs(liq_long - 90.5) < 1e-6

    # 10x short, MMR=0.005, no extra fees -> 100 * (1 + 0.1 - 0.005) = 109.5
    liq_short = compute_liquidation_price("short", entry_price=100.0, leverage=10.0, mmr=0.005)
    assert abs(liq_short - 109.5) < 1e-6


@pytest.mark.asyncio
async def test_paper_spot_and_futures_liquidation_and_funding(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        broker = PaperBroker(db, account_id="control", initial_balances={"USDT": 10_000.0}, slippage_bps=0.0, taker_fee_bps=10.0)
        await broker.initialize_wallet(reset=True)

        # 1. Spot Buy
        buy_sig = UnifiedSignal(
            symbol="BTC/USDT",
            market_type=MarketType.SPOT,
            action=SignalAction.BUY_SPOT,
            entry_price=50_000.0,
            sizing=SignalSizing(mode="fixed_quote", fixed_quote_amount=1_000.0, computed_notional=1_000.0),
        )
        res_buy = await broker.execute_signal(buy_sig)
        assert res_buy.ok is True
        assert abs(res_buy.filled_qty - 0.02) < 1e-9

        # 2. Open 10x Perpetual Long
        long_sig = UnifiedSignal(
            symbol="ETH/USDT:USDT",
            market_type=MarketType.FUTURES_PERP,
            action=SignalAction.OPEN_LONG,
            entry_price=2_000.0,
            stop_loss=1_900.0,
            take_profits=[TakeProfitTarget(price=2_200.0, close_pct=100.0)],
            sizing=SignalSizing(mode="fixed_quote", fixed_quote_amount=2_000.0, computed_notional=2_000.0),
            futures_or_margin=FuturesOrMarginSpec(margin_mode="isolated", leverage=10.0),
        )
        res_long = await broker.execute_signal(long_sig)
        assert res_long.ok is True
        positions = await broker.fetch_open_positions()
        assert len(positions) == 1
        liq_before = positions[0].liquidation_price

        # Apply positive funding rate -> long pays funding -> liquidation price moves UP (tighter)
        paid = await broker.apply_funding("ETH/USDT:USDT", funding_rate=0.001, mark_price=2_000.0)
        assert paid > 0
        positions_after = await broker.fetch_open_positions()
        assert positions_after[0].liquidation_price > liq_before

        # Conservative candle order: BOTH SL (1900) and TP (2200) inside same bar -> SL triggers first!
        events = await broker.process_candle("ETH/USDT:USDT", high=2_250.0, low=1_890.0, close=2_100.0)
        assert len(events) == 1
        assert events[0].message == "stop_loss"

        # 3. Open 10x Short and verify liquidation trigger
        short_sig = UnifiedSignal(
            symbol="SOL/USDT:USDT",
            market_type=MarketType.FUTURES_PERP,
            action=SignalAction.OPEN_SHORT,
            entry_price=100.0,
            sizing=SignalSizing(mode="fixed_quote", fixed_quote_amount=1_000.0, computed_notional=1_000.0),
            futures_or_margin=FuturesOrMarginSpec(margin_mode="isolated", leverage=10.0),
        )
        res_short = await broker.execute_signal(short_sig)
        assert res_short.ok is True
        liq_events = await broker.process_candle("SOL/USDT:USDT", high=115.0, low=99.0, close=112.0)
        assert len(liq_events) == 1
        assert liq_events[0].status == "liquidated"
    finally:
        await db.close()
