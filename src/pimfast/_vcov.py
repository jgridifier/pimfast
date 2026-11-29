"""Jackknife variance estimator (leave-one-cluster-out)."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._pairs import within_pairs
from ._core import fit as _fit_core


def vcov_jack(
    X: NDArray,
    Y: NDArray,
    block: NDArray,
    cluster: NDArray,
) -> NDArray:
    """Leave-one-cluster-out jackknife variance.

    For each cluster g, refit on all observations except those in g,
    then compute the jackknife variance of the resulting estimates.

    Parameters
    ----------
    X:
        (n, k) or (n,) covariate array.
    Y:
        (n,) outcome array.
    block:
        (n,) block identifiers.
    cluster:
        (n,) cluster identifiers.

    Returns
    -------
    (k, k) covariance matrix.

    Raises
    ------
    ValueError
        If fewer than 2 clusters are present.
    """
    clusters = np.unique(cluster)
    G = len(clusters)
    if G < 2:
        raise ValueError(
            f"vcov_jack requires at least 2 clusters; got {G}."
        )
    betas = []
    for c in clusters:
        keep = cluster != c
        b_keep = np.asarray(block)[keep]
        order = np.argsort(b_keep, kind="stable")
        b_ord = b_keep[order]
        X_ord = np.asarray(X)[keep][order]
        Y_ord = np.asarray(Y)[keep][order]
        pairs_keep = within_pairs(b_ord)
        result = _fit_core(X_ord, Y_ord, pairs_keep)
        betas.append(result["beta"])
    betas = np.array(betas)
    d = betas - betas.mean(0)
    return (G - 1) / G * d.T @ d
