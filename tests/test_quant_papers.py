"""Unit tests for all battle-tested academic quant models in core/quant/."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.quant.dsr_gate import compute_deflated_sharpe_ratio
from core.quant.hrp import compute_hrp_weights
from core.quant.regime import detect_market_regime
from core.quant.sizing import compute_position_size, fractional_kelly_fraction, volatility_managed_scalar
from core.quant.triple_barrier import apply_triple_barrier, build_meta_labels, purged_embargoed_cv_splits
from core.quant.ts_momentum import compute_ts_momentum


def test_ts_momentum_uptrend_and_downtrend() -> None:
    up = pd.Series(np.linspace(100.0, 200.0, 80))
    down = pd.Series(np.linspace(200.0, 100.0, 80))

    res_up = compute_ts_momentum(up, lookbacks=(12, 24, 48))
    res_down = compute_ts_momentum(down, lookbacks=(12, 24, 48))

    assert res_up.direction == 1
    assert res_up.signal > 0.2
    assert res_down.direction == -1
    assert res_down.signal < -0.2


def test_markov_regime_switching_and_fallback() -> None:
    rng = np.random.default_rng(42)
    calm = rng.normal(0.002, 0.003, size=70)
    stress = rng.normal(-0.001, 0.035, size=40)
    combined = pd.Series(np.concatenate([calm, stress]))

    res = detect_market_regime(combined, min_markov_obs=80)
    assert res.regime in {"calm_trend", "mean_reverting_chop", "high_vol_stress"}
    assert abs(sum(res.strategy_weights.values()) - 1.0) < 1e-6

    # Short series triggers rolling fallback cleanly
    short_res = detect_market_regime(pd.Series(calm[:25]), min_markov_obs=80)
    assert short_res.method == "rolling_fallback"


def test_vol_managed_scaling_and_fractional_kelly() -> None:
    # Lower vol -> higher scalar (capped); higher vol -> lower scalar
    s_quiet = volatility_managed_scalar(0.05, target_vol_annual=0.20, cap=2.0)
    s_wild = volatility_managed_scalar(0.80, target_vol_annual=0.20, cap=2.0)
    assert s_quiet == 2.0
    assert abs(s_wild - 0.25) < 1e-6

    # Kelly: p=0.6, b=2.0 -> raw = (0.6*2 - 0.4)/2 = 0.4; quarter-Kelly = 0.10
    raw_k, frac_k = fractional_kelly_fraction(win_prob=0.60, payoff_ratio=2.0, kelly_fraction=0.25)
    assert abs(raw_k - 0.40) < 1e-6
    assert abs(frac_k - 0.10) < 1e-6

    # Negative edge -> 0 allocation
    _, zero_k = fractional_kelly_fraction(win_prob=0.20, payoff_ratio=1.0, kelly_fraction=0.25)
    assert zero_k == 0.0

    sized = compute_position_size(
        equity=10_000.0,
        entry_price=50_000.0,
        win_prob=0.60,
        payoff_ratio=2.0,
        realized_vol_annual=0.20,
        stop_loss=49_000.0,
    )
    assert sized.target_notional > 0
    assert sized.quantity > 0


def test_hierarchical_risk_parity_allocates_more_to_lower_vol_uncorrelated() -> None:
    rng = np.random.default_rng(7)
    n = 200
    factor = rng.normal(0, 0.02, size=n)
    df = pd.DataFrame(
        {
            "BTC": factor + rng.normal(0, 0.005, size=n),
            "ETH": factor + rng.normal(0, 0.005, size=n),
            "GOLD": rng.normal(0, 0.005, size=n),  # low vol, uncorrelated
        }
    )
    weights = compute_hrp_weights(df)
    assert set(weights.keys()) == {"BTC", "ETH", "GOLD"}
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert weights["GOLD"] > weights["BTC"]
    assert weights["GOLD"] > weights["ETH"]


def test_triple_barrier_and_purged_embargoed_cv() -> None:
    prices = pd.Series([100, 101, 105, 104, 103, 98, 97, 99, 100, 102, 106, 108], dtype=float)
    sides = pd.Series([1, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=int)
    vols = pd.Series([0.02] * len(prices), dtype=float)

    events = apply_triple_barrier(prices, sides, vols, pt_mult=2.0, sl_mult=1.0, max_holding_bars=4)
    assert len(events) == 3
    assert events[0].barrier_hit == "pt" and events[0].label == 1
    meta = build_meta_labels(events)
    assert list(meta) == [1, 1, 1]

    # Purged & embargoed CV must have zero overlap between train event spans and test fold
    n_samples = 50
    event_ends = np.minimum(n_samples - 1, np.arange(n_samples) + 3)
    for train_idx, test_idx in purged_embargoed_cv_splits(n_samples, event_ends, n_splits=5, embargo_pct=0.04):
        assert len(set(train_idx) & set(test_idx)) == 0
        test_start, test_max_end = int(test_idx.min()), int(event_ends[test_idx].max())
        for ti in train_idx:
            assert not (ti <= test_max_end and event_ends[ti] >= test_start)


def test_deflated_sharpe_ratio_penalizes_multiple_trials() -> None:
    rng = np.random.default_rng(99)
    # Strong positive edge
    good_rets = rng.normal(0.008, 0.01, size=120)
    res_1 = compute_deflated_sharpe_ratio(good_rets, num_trials=1, threshold=0.95)
    res_50 = compute_deflated_sharpe_ratio(good_rets, num_trials=50, threshold=0.95)
    assert res_1.dsr > 0.95 and res_1.passed is True
    assert res_50.dsr <= res_1.dsr  # more trials increases expected max SR benchmark

    # Pure noise should fail DSR gate
    noise_rets = rng.normal(0.0, 0.01, size=120)
    res_noise = compute_deflated_sharpe_ratio(noise_rets, num_trials=20, threshold=0.95)
    assert res_noise.passed is False
