"""Deflated Sharpe Ratio (Bailey & López de Prado, 2014, Journal of Portfolio Management)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as scipy_skew

EULER_MASCHERONI = 0.5772156649015329


@dataclass
class DSRResult:
    observed_sharpe: float
    expected_max_sharpe: float
    dsr: float  # probability in [0, 1] that true Sharpe > 0 after multiple-testing penalty
    num_trials: int
    skewness: float
    excess_kurtosis: float
    passed: bool
    threshold: float


def compute_deflated_sharpe_ratio(
    returns: np.ndarray | list[float],
    num_trials: int = 1,
    threshold: float = 0.95,
    periods_per_year: float = 252.0,
    sr_benchmark_std: float | None = None,
) -> DSRResult:
    """Compute the Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Adjusts observed Sharpe ratio for non-normality (skewness, kurtosis) and
    selection bias from ``num_trials`` tested strategy variations.
    """
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    trials = max(1, int(num_trials))

    if n < 5 or float(np.std(arr, ddof=1)) <= 1e-12:
        return DSRResult(
            observed_sharpe=0.0,
            expected_max_sharpe=0.0,
            dsr=0.0,
            num_trials=trials,
            skewness=0.0,
            excess_kurtosis=0.0,
            passed=False,
            threshold=threshold,
        )

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    sr_per_period = mean_r / std_r
    sr_annual = sr_per_period * np.sqrt(periods_per_year)

    g3 = float(scipy_skew(arr, bias=False)) if n >= 3 else 0.0
    g4_excess = float(scipy_kurtosis(arr, fisher=True, bias=False)) if n >= 4 else 0.0
    g4 = g4_excess + 3.0  # standard kurtosis

    # Expected maximum Sharpe ratio across `trials` independent trials (False Strategy Theorem)
    if trials == 1:
        sr_star_period = 0.0
    else:
        # Variance of Sharpe ratio across trials (in per-period units)
        sr_var = (sr_benchmark_std**2) if sr_benchmark_std is not None else max(1e-6, 1.0 / n)
        z1 = norm.ppf(1.0 - 1.0 / trials)
        z2 = norm.ppf(1.0 - 1.0 / (trials * np.e))
        sr_star_period = float(np.sqrt(sr_var) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))

    # Standard error of SR accounting for skewness and kurtosis
    denom_inner = 1.0 - g3 * sr_per_period + ((g4 - 1.0) / 4.0) * (sr_per_period**2)
    denom_inner = max(1e-8, denom_inner)
    z_stat = (sr_per_period - sr_star_period) * np.sqrt(n - 1.0) / np.sqrt(denom_inner)
    dsr_val = float(norm.cdf(z_stat))

    return DSRResult(
        observed_sharpe=float(sr_annual),
        expected_max_sharpe=float(sr_star_period * np.sqrt(periods_per_year)),
        dsr=dsr_val,
        num_trials=trials,
        skewness=g3,
        excess_kurtosis=g4_excess,
        passed=bool(dsr_val >= threshold),
        threshold=threshold,
    )
