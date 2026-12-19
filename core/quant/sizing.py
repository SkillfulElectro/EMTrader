"""Volatility-Managed Scaling (Moreira & Muir, 2017) & Fractional Kelly (MacLean, Thorp & Ziemba, 2010)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SizingResult:
    vol_scalar: float
    raw_kelly: float
    fractional_kelly: float
    target_notional: float
    quantity: float


def volatility_managed_scalar(
    realized_vol_annual: float,
    target_vol_annual: float = 0.20,
    cap: float = 2.0,
    floor: float = 0.1,
) -> float:
    """Moreira & Muir (2017): scale exposure inversely to realized volatility, capped."""
    if realized_vol_annual <= 1e-8:
        return cap
    raw = target_vol_annual / realized_vol_annual
    return float(max(floor, min(cap, raw)))


def fractional_kelly_fraction(
    win_prob: float,
    payoff_ratio: float,
    kelly_fraction: float = 0.25,
    max_fraction: float = 0.25,
) -> tuple[float, float]:
    """MacLean, Thorp & Ziemba (2010): f* = (p*b - (1 - p)) / b, scaled by kelly_fraction."""
    p = max(0.0, min(1.0, float(win_prob)))
    b = max(1e-6, float(payoff_ratio))
    raw_kelly = (p * b - (1.0 - p)) / b
    if raw_kelly <= 0.0:
        return float(raw_kelly), 0.0
    frac = min(max_fraction, raw_kelly * max(0.0, float(kelly_fraction)))
    return float(raw_kelly), float(frac)


def compute_position_size(
    equity: float,
    entry_price: float,
    win_prob: float,
    payoff_ratio: float,
    realized_vol_annual: float,
    target_vol_annual: float = 0.20,
    vol_cap: float = 2.0,
    kelly_fraction: float = 0.25,
    max_risk_pct: float = 2.0,
    stop_loss: float | None = None,
    leverage: float = 1.0,
) -> SizingResult:
    """Combine Volatility-Managed Scaling and Fractional Kelly into target notional & quantity."""
    if equity <= 0 or entry_price <= 0:
        return SizingResult(0.0, 0.0, 0.0, 0.0, 0.0)

    v_scalar = volatility_managed_scalar(realized_vol_annual, target_vol_annual, cap=vol_cap)
    raw_k, frac_k = fractional_kelly_fraction(win_prob, payoff_ratio, kelly_fraction=kelly_fraction)

    # Capital fraction to risk/allocate
    if frac_k <= 0.0:
        return SizingResult(v_scalar, raw_k, 0.0, 0.0, 0.0)

    risk_budget_frac = min(frac_k * v_scalar, max_risk_pct / 100.0)
    risk_dollars = equity * risk_budget_frac

    if stop_loss is not None and stop_loss > 0 and abs(entry_price - stop_loss) > 1e-12:
        stop_dist_pct = abs(entry_price - stop_loss) / entry_price
        notional = risk_dollars / stop_dist_pct
    else:
        notional = risk_dollars * max(1.0, leverage)

    # Cap notional to equity * leverage
    max_notional = equity * max(1.0, leverage)
    notional = float(max(0.0, min(notional, max_notional)))
    qty = notional / entry_price
    return SizingResult(
        vol_scalar=v_scalar,
        raw_kelly=raw_k,
        fractional_kelly=frac_k,
        target_notional=notional,
        quantity=qty,
    )
