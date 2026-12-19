"""Multi-Timeframe (MTF) Sync Layer with zero look-ahead alignment and Readiness Matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable

import numpy as np
import pandas as pd

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "12h": 43200,
    "1d": 86400,
    "1w": 604800,
}


def timeframe_to_timedelta(tf: str) -> timedelta:
    tf_clean = tf.strip().lower()
    if tf_clean in TIMEFRAME_SECONDS:
        return timedelta(seconds=TIMEFRAME_SECONDS[tf_clean])
    unit = tf_clean[-1]
    qty = int(tf_clean[:-1])
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}.get(unit)
    if mult is None:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return timedelta(seconds=qty * mult)


def normalize_ohlcv_frame(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Validate, sort, and compute bar-close ``available_at`` timestamps + normalized features."""
    required_cols = {"open_time", "open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"OHLCV DataFrame missing columns: {sorted(missing)}")

    out = df.copy()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True)
    out = out.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)

    tf_delta = timeframe_to_timedelta(timeframe)
    out["available_at"] = out["open_time"] + tf_delta

    # Scale-invariant cross-asset features (works identically for USDT, IRT/RLS, equities, FX)
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    prev_close = close.shift(1)

    out["log_return"] = np.log(close / prev_close.replace(0, np.nan)).fillna(0.0)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(window=14, min_periods=1).mean()
    out["atr_pct"] = (atr_14 / close.replace(0, np.nan)).fillna(0.0)

    ret_mean = out["log_return"].rolling(window=20, min_periods=2).mean()
    ret_std = out["log_return"].rolling(window=20, min_periods=2).std().replace(0, np.nan)
    out["return_zscore"] = ((out["log_return"] - ret_mean) / ret_std).fillna(0.0).clip(-6.0, 6.0)
    return out


def align_higher_timeframe(
    base_df: pd.DataFrame,
    base_tf: str,
    htf_df: pd.DataFrame,
    htf_tf: str,
    prefix: str = "htf",
    columns: Iterable[str] = ("close", "log_return", "atr_pct", "return_zscore"),
) -> pd.DataFrame:
    """Strictly align higher-timeframe candles to base-timeframe bars by bar close.

    A higher-timeframe candle opened at ``t`` with duration ``D`` is ONLY visible
    once ``base.available_at >= htf.available_at`` (i.e. ``open_time + D``),
    enforced via backward ``pd.merge_asof``. Look-ahead bias is impossible.
    """
    base_norm = normalize_ohlcv_frame(base_df, base_tf)
    htf_norm = normalize_ohlcv_frame(htf_df, htf_tf)

    selected = ["available_at"] + [c for c in columns if c in htf_norm.columns]
    htf_renamed = htf_norm[selected].copy()
    rename_map = {c: f"{prefix}_{c}" for c in selected if c != "available_at"}
    htf_renamed = htf_renamed.rename(columns=rename_map)
    htf_renamed[f"{prefix}_available_at"] = htf_renamed["available_at"]

    merged = pd.merge_asof(
        base_norm.sort_values("available_at"),
        htf_renamed.sort_values("available_at"),
        on="available_at",
        direction="backward",
        allow_exact_matches=True,
    )
    return merged


@dataclass
class FeedStatus:
    symbol: str
    timeframe: str
    bar_count: int = 0
    min_required: int = 30
    ordered: bool = False
    last_bar_close: datetime | None = None
    fresh: bool = False
    ready: bool = False
    reason: str = "not_initialized"


class MTFRouter:
    """Manages multi-timeframe candle caches and a strict (symbol, timeframe) Readiness Matrix."""

    def __init__(self, staleness_multiplier: float = 2.5) -> None:
        self.staleness_multiplier = staleness_multiplier
        self._frames: dict[tuple[str, str], pd.DataFrame] = {}
        self._requirements: dict[tuple[str, str], int] = {}

    def register_requirement(self, symbol: str, timeframe: str, min_bars: int = 30) -> None:
        self._requirements[(symbol, timeframe)] = max(1, int(min_bars))

    def update_candles(self, symbol: str, timeframe: str, df: pd.DataFrame) -> pd.DataFrame:
        norm = normalize_ohlcv_frame(df, timeframe)
        self._frames[(symbol, timeframe)] = norm
        return norm

    def get_frame(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        return self._frames.get((symbol, timeframe))

    def get_aligned_bundle(
        self,
        symbol: str,
        entry_tf: str,
        setup_tf: str,
        regime_tf: str,
    ) -> pd.DataFrame:
        entry = self._frames.get((symbol, entry_tf))
        setup = self._frames.get((symbol, setup_tf))
        regime = self._frames.get((symbol, regime_tf))
        if entry is None or setup is None or regime is None:
            raise ValueError(f"Missing MTF frames for {symbol} ({entry_tf}, {setup_tf}, {regime_tf})")

        with_setup = align_higher_timeframe(entry, entry_tf, setup, setup_tf, prefix="setup")
        with_both = align_higher_timeframe(with_setup, entry_tf, regime, regime_tf, prefix="regime")
        return with_both

    def check_feed_status(
        self,
        symbol: str,
        timeframe: str,
        now: datetime | None = None,
    ) -> FeedStatus:
        ref_now = now or datetime.now(timezone.utc)
        min_req = self._requirements.get((symbol, timeframe), 30)
        df = self._frames.get((symbol, timeframe))
        if df is None or df.empty:
            return FeedStatus(
                symbol=symbol,
                timeframe=timeframe,
                min_required=min_req,
                reason="no_data",
            )

        ordered = bool(df["open_time"].is_monotonic_increasing and df["available_at"].is_monotonic_increasing)
        last_close = df["available_at"].iloc[-1].to_pydatetime()
        if last_close.tzinfo is None:
            last_close = last_close.replace(tzinfo=timezone.utc)
        tf_sec = timeframe_to_timedelta(timeframe).total_seconds()
        max_age = tf_sec * self.staleness_multiplier
        age_sec = (ref_now - last_close).total_seconds()
        fresh = age_sec <= max_age
        count_ok = len(df) >= min_req
        ready = ordered and fresh and count_ok

        reason = "ready"
        if not count_ok:
            reason = f"insufficient_bars ({len(df)}/{min_req})"
        elif not ordered:
            reason = "non_monotonic_timestamps"
        elif not fresh:
            reason = f"stale_feed ({age_sec:.0f}s > {max_age:.0f}s)"

        return FeedStatus(
            symbol=symbol,
            timeframe=timeframe,
            bar_count=len(df),
            min_required=min_req,
            ordered=ordered,
            last_bar_close=last_close,
            fresh=fresh,
            ready=ready,
            reason=reason,
        )

    def readiness_matrix(self, now: datetime | None = None) -> dict[tuple[str, str], FeedStatus]:
        keys = sorted(set(self._requirements.keys()) | set(self._frames.keys()))
        return {k: self.check_feed_status(k[0], k[1], now=now) for k in keys}

    def is_symbol_ready(self, symbol: str, timeframes: Iterable[str], now: datetime | None = None) -> bool:
        return all(self.check_feed_status(symbol, tf, now=now).ready for tf in timeframes)
