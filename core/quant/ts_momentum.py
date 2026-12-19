"""Time-Series Momentum (Moskowitz, Ooi & Pedersen, 2012, JFE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class TSMomentumResult:
    signal: float  # continuous volatility-scaled signal in [-1, 1]
    direction: int  # -1, 0, +1
    realized_vol_annual: float
    horizon_scores: dict[int, float]


def compute_ts_momentum(
    close: pd.Series,
    lookbacks: Sequence[int] = (12, 24, 48),
    vol_window: int = 20,
    periods_per_year: float = 365.0 * 24.0,
    target_vol_annual: float = 0.20,
    vol_floor: float = 0.02,
) -> TSMomentumResult:
    """Compute Moskowitz-Ooi-Pedersen (2012) volatility-scaled time-series momentum.

    For each lookback horizon ``k``, computes excess log return ``r_{t-k:t}``,
    scales its sign/magnitude by ``target_vol / realized_vol``, and averages
    across horizons into a bounded ``[-1, 1]`` signal.
    """
    prices = pd.Series(close, dtype=float).dropna()
    if len(prices) < 5:
        return TSMomentumResult(signal=0.0, direction=0, realized_vol_annual=vol_floor, horizon_scores={})

    log_rets = np.log(prices / prices.shift(1)).dropna()
    ewm_std = float(log_rets.ewm(span=max(2, vol_window), adjust=False).std().iloc[-1])
    if not np.isfinite(ewm_std) or ewm_std <= 0:
        realized_vol = vol_floor
    else:
        realized_vol = max(vol_floor, ewm_std * np.sqrt(periods_per_year))

    vol_scale = min(2.0, target_vol_annual / realized_vol)
    horizon_scores: dict[int, float] = {}
    valid_scores: list[float] = []

    for lb in lookbacks:
        if len(prices) > lb:
            cum_ret = float(np.log(prices.iloc[-1] / prices.iloc[-1 - lb]))
            # Volatility-normalized return z-score mapped smoothly to [-1, 1]
            expected_sd = max(1e-6, (realized_vol / np.sqrt(periods_per_year)) * np.sqrt(lb))
            z = cum_ret / expected_sd
            score = float(np.tanh(0.5 * z) * min(1.5, vol_scale))
            score = float(np.clip(score, -1.0, 1.0))
            horizon_scores[int(lb)] = score
            valid_scores.append(score)

    if not valid_scores:
        return TSMomentumResult(signal=0.0, direction=0, realized_vol_annual=realized_vol, horizon_scores={})

    combined = float(np.clip(np.mean(valid_scores), -1.0, 1.0))
    direction = 1 if combined > 0.05 else (-1 if combined < -0.05 else 0)
    return TSMomentumResult(
        signal=combined,
        direction=direction,
        realized_vol_annual=realized_vol,
        horizon_scores=horizon_scores,
    )
