"""Hierarchical Risk Parity (López de Prado, 2016, Journal of Portfolio Management)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def _get_quasi_diag(link: np.ndarray) -> list[int]:
    """Quasi-diagonalization ordering from hierarchical linkage matrix."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _get_cluster_var(cov: pd.DataFrame, cluster_items: list[str]) -> float:
    sub_cov = cov.loc[cluster_items, cluster_items]
    diag = np.diag(sub_cov.to_numpy())
    diag = np.where(diag <= 1e-12, 1e-12, diag)
    ivp = 1.0 / diag
    ivp /= ivp.sum()
    return float(ivp @ sub_cov.to_numpy() @ ivp)


def _recursive_bisection(cov: pd.DataFrame, sort_ix: list[str]) -> pd.Series:
    weights = pd.Series(1.0, index=sort_ix, dtype=float)
    clusters: list[list[str]] = [sort_ix]
    while clusters:
        next_clusters: list[list[str]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_left = _get_cluster_var(cov, left)
            var_right = _get_cluster_var(cov, right)
            denom = var_left + var_right
            alpha = 0.5 if denom <= 1e-15 else 1.0 - var_left / denom
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    return weights / weights.sum()


def compute_hrp_weights(returns_df: pd.DataFrame) -> dict[str, float]:
    """Compute Hierarchical Risk Parity weights without matrix inversion.

    Returns a dictionary ``{asset: weight}`` summing to 1.0.
    """
    clean = returns_df.dropna(how="all").fillna(0.0)
    assets = list(clean.columns)
    if not assets:
        return {}
    if len(assets) == 1:
        return {assets[0]: 1.0}

    cov = clean.cov()
    corr = clean.corr().fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr, 1.0)

    # Distance metric: d(i,j) = sqrt(0.5 * (1 - corr(i,j)))
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    order_idx = _get_quasi_diag(link)
    sorted_assets = [assets[i] for i in order_idx]
    weights = _recursive_bisection(cov, sorted_assets)
    return {asset: float(weights[asset]) for asset in assets}
