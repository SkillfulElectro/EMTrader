"""Triple-Barrier Labeling, Meta-Labeling & Purged/Embargoed CV (López de Prado, 2018)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class TripleBarrierEvent:
    entry_idx: int
    exit_idx: int
    side: int  # +1 long, -1 short
    label: int  # +1 TP hit, -1 SL hit, 0 vertical time barrier
    return_pct: float
    barrier_hit: str  # "pt", "sl", "vertical"


def apply_triple_barrier(
    prices: pd.Series,
    side_signals: pd.Series,
    volatility: pd.Series,
    pt_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_holding_bars: int = 24,
) -> list[TripleBarrierEvent]:
    """Label candidate signals using upper profit-taking, lower stop-loss, and vertical time barriers.

    Conservative rule: if both PT and SL are breached on the same bar, SL wins.
    """
    p = prices.to_numpy(dtype=float)
    sides = side_signals.to_numpy(dtype=int)
    vols = volatility.to_numpy(dtype=float)
    n = len(p)
    events: list[TripleBarrierEvent] = []

    for i in range(n - 1):
        side = int(sides[i])
        if side == 0 or not np.isfinite(p[i]) or p[i] <= 0:
            continue
        vol = max(1e-5, float(vols[i]) if np.isfinite(vols[i]) else 0.01)
        pt_thresh = pt_mult * vol
        sl_thresh = sl_mult * vol
        end_idx = min(n - 1, i + max_holding_bars)

        hit_idx = end_idx
        hit_type = "vertical"
        label = 0
        final_ret = side * (p[end_idx] - p[i]) / p[i]

        for j in range(i + 1, end_idx + 1):
            ret = side * (p[j] - p[i]) / p[i]
            hit_sl = ret <= -sl_thresh
            hit_pt = ret >= pt_thresh
            if hit_sl:
                hit_idx = j
                hit_type = "sl"
                label = -1
                final_ret = ret
                break
            if hit_pt:
                hit_idx = j
                hit_type = "pt"
                label = 1
                final_ret = ret
                break

        events.append(
            TripleBarrierEvent(
                entry_idx=i,
                exit_idx=hit_idx,
                side=side,
                label=label,
                return_pct=float(final_ret),
                barrier_hit=hit_type,
            )
        )
    return events


def build_meta_labels(events: list[TripleBarrierEvent]) -> np.ndarray:
    """Convert triple-barrier outcomes into binary meta-labels (1 = profitable trade, 0 = skip/loss)."""
    return np.array([1 if (e.label == 1 or (e.label == 0 and e.return_pct > 0)) else 0 for e in events], dtype=int)


def purged_embargoed_cv_splits(
    n_samples: int,
    event_ends: np.ndarray | list[int],
    n_splits: int = 5,
    embargo_pct: float = 0.02,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Generate Purged & Embargoed K-Fold splits preventing label leakage across overlapping events.

    Any training sample whose event span ``[i, event_ends[i]]`` overlaps the test fold
    is purged, and samples immediately following the test fold within ``embargo_pct * n_samples``
    are embargoed from training.
    """
    if n_splits < 2 or n_samples < n_splits:
        raise ValueError("n_samples must be >= n_splits >= 2")

    ends = np.asarray(event_ends, dtype=int)
    if len(ends) != n_samples:
        raise ValueError("event_ends must have length n_samples")

    indices = np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    embargo_size = max(1, int(np.ceil(n_samples * embargo_pct))) if embargo_pct > 0 else 0

    current = 0
    for fold_size in fold_sizes:
        test_start, test_end = current, current + fold_size
        current = test_end
        test_idx = indices[test_start:test_end]
        test_max_end = int(ends[test_idx].max()) if len(test_idx) > 0 else test_end - 1

        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_start:test_end] = False

        # Purge training samples whose label span overlaps the test window [test_start, test_max_end]
        for idx in range(n_samples):
            if not train_mask[idx]:
                continue
            if idx <= test_max_end and ends[idx] >= test_start:
                train_mask[idx] = False

        # Embargo samples right after test_end
        if embargo_size > 0 and test_end < n_samples:
            embargo_stop = min(n_samples, test_end + embargo_size)
            train_mask[test_end:embargo_stop] = False

        yield indices[train_mask], test_idx
