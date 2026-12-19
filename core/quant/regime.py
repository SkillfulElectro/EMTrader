"""Markov Regime Switching (Hamilton, 1989, Econometrica) with fast fallback."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RegimeDetectionResult:
    regime: str  # "calm_trend", "mean_reverting_chop", "high_vol_stress"
    state_probabilities: dict[str, float]
    strategy_weights: dict[str, float]
    method: str  # "markov_switching" or "rolling_fallback"


REGIME_STRATEGY_WEIGHTS: dict[str, dict[str, float]] = {
    "calm_trend": {"ts_momentum": 0.60, "mean_reversion": 0.15, "regime_alignment": 0.25},
    "mean_reverting_chop": {"ts_momentum": 0.20, "mean_reversion": 0.55, "regime_alignment": 0.25},
    "high_vol_stress": {"ts_momentum": 0.35, "mean_reversion": 0.15, "regime_alignment": 0.50},
}


def detect_market_regime(
    returns: pd.Series,
    min_markov_obs: int = 80,
) -> RegimeDetectionResult:
    """Detect hidden market regime using Hamilton (1989) Markov Switching.

    Uses ``statsmodels.tsa.regime_switching.markov_regression.MarkovRegression``
    with switching variance when enough observations exist, falling back cleanly
    to rolling volatility/trend classification on short samples or convergence failure.
    """
    rets = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(rets) < 10:
        return RegimeDetectionResult(
            regime="mean_reverting_chop",
            state_probabilities={"calm_trend": 0.33, "mean_reverting_chop": 0.34, "high_vol_stress": 0.33},
            strategy_weights=dict(REGIME_STRATEGY_WEIGHTS["mean_reverting_chop"]),
            method="rolling_fallback",
        )

    if len(rets) >= min_markov_obs and float(rets.std()) > 1e-9:
        try:
            from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

            scaled = rets.iloc[-300:] * 100.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = MarkovRegression(
                    scaled.to_numpy(),
                    k_regimes=2,
                    trend="c",
                    switching_variance=True,
                )
                res = model.fit(disp=False, maxiter=50)

            probs = res.smoothed_marginal_probabilities
            last_probs = np.asarray(probs)[-1]
            # Identify which regime index has higher variance
            sigma_vals = [float(res.params[i]) for i in range(len(res.params) - 2, len(res.params))]
            high_vol_idx = int(np.argmax(sigma_vals))
            low_vol_idx = 1 - high_vol_idx

            p_stress = float(np.clip(last_probs[high_vol_idx], 0.0, 1.0))
            p_calm = float(np.clip(last_probs[low_vol_idx], 0.0, 1.0))

            recent_mean = float(rets.iloc[-20:].mean())
            recent_std = max(1e-8, float(rets.iloc[-20:].std()))
            trend_tstat = abs(recent_mean) / (recent_std / np.sqrt(20))

            if p_stress >= 0.60:
                regime = "high_vol_stress"
                state_probs = {"calm_trend": p_calm * 0.5, "mean_reverting_chop": p_calm * 0.5, "high_vol_stress": p_stress}
            elif trend_tstat >= 1.2:
                regime = "calm_trend"
                state_probs = {"calm_trend": p_calm * 0.75, "mean_reverting_chop": p_calm * 0.25, "high_vol_stress": p_stress}
            else:
                regime = "mean_reverting_chop"
                state_probs = {"calm_trend": p_calm * 0.25, "mean_reverting_chop": p_calm * 0.75, "high_vol_stress": p_stress}

            return RegimeDetectionResult(
                regime=regime,
                state_probabilities=state_probs,
                strategy_weights=dict(REGIME_STRATEGY_WEIGHTS[regime]),
                method="markov_switching",
            )
        except Exception:
            pass

    # Fast rolling volatility + trend fallback
    long_vol = max(1e-8, float(rets.std()))
    short_vol = max(1e-8, float(rets.iloc[-min(20, len(rets)):].std()))
    vol_ratio = short_vol / long_vol
    recent_mean = float(rets.iloc[-min(20, len(rets)):].mean())
    trend_tstat = abs(recent_mean) / (short_vol / np.sqrt(min(20, len(rets))))

    if vol_ratio >= 1.4:
        regime = "high_vol_stress"
        probs_map = {"calm_trend": 0.15, "mean_reverting_chop": 0.15, "high_vol_stress": 0.70}
    elif trend_tstat >= 1.1:
        regime = "calm_trend"
        probs_map = {"calm_trend": 0.70, "mean_reverting_chop": 0.20, "high_vol_stress": 0.10}
    else:
        regime = "mean_reverting_chop"
        probs_map = {"calm_trend": 0.20, "mean_reverting_chop": 0.65, "high_vol_stress": 0.15}

    return RegimeDetectionResult(
        regime=regime,
        state_probabilities=probs_map,
        strategy_weights=dict(REGIME_STRATEGY_WEIGHTS[regime]),
        method="rolling_fallback",
    )
