"""Tests for MTF bar-close alignment (zero look-ahead bias) and Readiness Matrix."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.data.mtf_router import MTFRouter, align_higher_timeframe, normalize_ohlcv_frame


def _build_bars(start: datetime, step_minutes: int, count: int, base_price: float = 100.0) -> pd.DataFrame:
    rows = []
    for i in range(count):
        t = start + timedelta(minutes=step_minutes * i)
        px = base_price + i * 10.0
        rows.append(
            {
                "open_time": t,
                "open": px,
                "high": px + 5.0,
                "low": px - 5.0,
                "close": px + 2.0,
                "volume": 100.0,
            }
        )
    return pd.DataFrame(rows)


def test_higher_timeframe_alignment_has_zero_lookahead() -> None:
    """A 1h candle opened at 10:00 closes at 11:00.

    15m candles closing at 10:15, 10:30, and 10:45 MUST ONLY see the 09:00-10:00 1h candle,
    never the in-progress 10:00-11:00 candle! Only at 11:00 may the 10:00-11:00 candle appear.
    """
    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    df_15m = _build_bars(t0, step_minutes=15, count=12, base_price=100.0)
    df_1h = _build_bars(t0, step_minutes=60, count=3, base_price=1000.0)
    # 1h candles:
    # idx 0: open 09:00, available_at 10:00, close 1002.0
    # idx 1: open 10:00, available_at 11:00, close 1012.0
    # idx 2: open 11:00, available_at 12:00, close 1022.0

    aligned = align_higher_timeframe(df_15m, "15m", df_1h, "1h", prefix="htf")

    for _, row in aligned.iterrows():
        if pd.notna(row["htf_available_at"]):
            # Strictly enforce no future data leakage
            assert row["htf_available_at"] <= row["available_at"]

    # Check 10:15, 10:30, 10:45 (available_at) still see 1002.0, NOT 1012.0
    mid_bars = aligned[
        (aligned["available_at"] > datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc))
        & (aligned["available_at"] < datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc))
    ]
    assert len(mid_bars) == 3
    assert all(val == 1002.0 for val in mid_bars["htf_close"])

    # At exactly 11:00 (15m bar opened at 10:45, available_at 11:00), 1012.0 becomes available
    at_11 = aligned[aligned["available_at"] == datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)]
    assert len(at_11) == 1
    assert float(at_11["htf_close"].iloc[0]) == 1012.0


def test_cross_asset_scale_invariance_usdt_vs_irt() -> None:
    """Features (log_return, atr_pct, return_zscore) must be identical regardless of currency scale."""
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    df_usdt = _build_bars(t0, step_minutes=15, count=40, base_price=50_000.0)
    df_irt = df_usdt.copy()
    for col in ("open", "high", "low", "close"):
        df_irt[col] = df_irt[col] * 700_000.0  # Rial scale

    norm_usdt = normalize_ohlcv_frame(df_usdt, "15m")
    norm_irt = normalize_ohlcv_frame(df_irt, "15m")

    assert np.allclose(norm_usdt["log_return"], norm_irt["log_return"], atol=1e-9)
    assert np.allclose(norm_usdt["atr_pct"], norm_irt["atr_pct"], atol=1e-9)
    assert np.allclose(norm_usdt["return_zscore"], norm_irt["return_zscore"], atol=1e-9)


def test_readiness_matrix_blocks_stale_and_short_feeds() -> None:
    router = MTFRouter(staleness_multiplier=2.0)
    router.register_requirement("BTC/USDT", "15m", min_bars=20)

    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    # Too few bars -> not ready
    short_df = _build_bars(now - timedelta(minutes=15 * 10), 15, 10)
    router.update_candles("BTC/USDT", "15m", short_df)
    assert not router.is_symbol_ready("BTC/USDT", ["15m"], now=now)

    # Stale bars -> not ready
    stale_df = _build_bars(now - timedelta(hours=10), 15, 25)
    router.update_candles("BTC/USDT", "15m", stale_df)
    assert not router.is_symbol_ready("BTC/USDT", ["15m"], now=now)

    # Fresh + complete -> ready
    fresh_df = _build_bars(now - timedelta(minutes=15 * 25), 15, 25)
    router.update_candles("BTC/USDT", "15m", fresh_df)
    assert router.is_symbol_ready("BTC/USDT", ["15m"], now=now)
