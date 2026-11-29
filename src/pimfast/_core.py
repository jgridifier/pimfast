"""Core fitting functions: pseudo-outcomes, Newton solver, variance estimators."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, ndtr


def pseudo(Y: NDArray, pairs: NDArray) -> NDArray:
    """Compute pseudo-outcomes I(Y_i < Y_j) + 0.5 * I(Y_i == Y_j).

    Parameters
    ----------
    Y:
        1-D outcome array.
    pairs:
        (npairs, 2) index array from :func:`within_pairs`.

    Returns
    -------
    ndarray of shape (npairs,)
    """
    yi, yj = Y[pairs[:, 0]], Y[pairs[:, 1]]
    return (yi < yj).astype(float) + 0.5 * (yi == yj).astype(float)


def _link_fns(link: str):
    """Return (cdf, pdf) for the requested link."""
    if link == "logit":
        def cdf(u):
            return expit(u)
        def pdf(u):
            p = expit(u)
            return p * (1.0 - p)
    elif link == "probit":
        def cdf(u):
            return ndtr(u)
        def pdf(u):
            from scipy.stats import norm
            return norm.pdf(u)
    else:
        raise ValueError(f"link must be 'logit' or 'probit', got {link!r}")
    return cdf, pdf


def fit(
    X: NDArray,
    Y: NDArray,
    pairs: NDArray,
    link: str = "logit",
    tol: float = 1e-12,
    maxit: int = 50,
) -> dict[str, Any]:
    """Fit a probabilistic index model by Newton-Raphson.

    Parameters
    ----------
    X:
        (n, k) or (n,) covariate array.
    Y:
        (n,) outcome array.
    pairs:
        (npairs, 2) index array from :func:`within_pairs`.
    link:
        Link function: ``'logit'`` (default) or ``'probit'``.
    tol:
        Convergence tolerance on the gradient norm.
    maxit:
        Maximum Newton iterations.

    Returns
    -------
    dict with keys:
        ``beta`` (k,), ``Z`` (npairs, k), ``I`` (npairs,), ``p`` (npairs,),
        ``A`` (k, k) Hessian, ``u`` (npairs, k) score contributions,
        ``converged`` bool.
    """
    X = np.asarray(X, float).reshape(len(Y), -1)
    Y = np.asarray(Y, float)
    Z = X[pairs[:, 1]] - X[pairs[:, 0]]
    I = pseudo(Y, pairs)
    cdf, pdf = _link_fns(link)
    b = np.zeros(Z.shape[1])
    converged = False
    for _ in range(maxit):
        p = cdf(Z @ b)
        w = pdf(Z @ b)
        U = Z.T @ (I - p)
        H = (Z * w[:, None]).T @ Z
        step = np.linalg.solve(H, U)
        b = b + step
        if np.max(np.abs(U)) < tol and np.max(np.abs(step)) < 1e-14:
            converged = True
            break
    p = cdf(Z @ b)
    w = pdf(Z @ b)
    A = (Z * w[:, None]).T @ Z
    u = Z * (I - p)[:, None]
    return dict(beta=b, Z=Z, I=I, p=p, A=A, u=u, converged=converged)


def _meat(u: NDArray, pairs: NDArray, gid: NDArray) -> NDArray:
    """Dyadic meat: sum_g S_g S_g' - sum_{unordered pair} V V'.

    Parameters
    ----------
    u:
        (npairs, k) score contributions.
    pairs:
        (npairs, 2) index array.
    gid:
        (n,) integer cluster ids for each observation.
    """
    g1, g2 = gid[pairs[:, 0]], gid[pairs[:, 1]]
    G = int(max(g1.max(), g2.max())) + 1
    k = u.shape[1]
    S = np.zeros((G, k))
    np.add.at(S, g1, u)
    np.add.at(S, g2, u)
    lo, hi = np.minimum(g1, g2), np.maximum(g1, g2)
    key = lo * G + hi
    _, inv = np.unique(key, return_inverse=True)
    V = np.zeros((inv.max() + 1, k))
    np.add.at(V, inv, u)
    return S.T @ S - V.T @ V


def vcov_sandwich(f: dict[str, Any], pairs: NDArray) -> NDArray:
    """Sandwich variance (each observation is its own cluster).

    This is the default variance in the reference implementation.

    Parameters
    ----------
    f:
        Fit dict from :func:`fit`.
    pairs:
        (npairs, 2) index array.

    Returns
    -------
    (k, k) covariance matrix.
    """
    n = int(pairs.max()) + 1
    Ai = np.linalg.inv(f["A"])
    return Ai @ _meat(f["u"], pairs, np.arange(n)) @ Ai


def vcov_firm(
    f: dict[str, Any],
    pairs: NDArray,
    cluster: NDArray,
    small: bool = True,
) -> NDArray:
    """Cluster-robust (dyadic) variance.

    Parameters
    ----------
    f:
        Fit dict from :func:`fit`.
    pairs:
        (npairs, 2) index array.
    cluster:
        (n,) cluster identifier array.
    small:
        Apply small-sample G/(G-1) correction (default True).

    Returns
    -------
    (k, k) covariance matrix.
    """
    _, gid = np.unique(cluster, return_inverse=True)
    G = int(gid.max()) + 1
    Ai = np.linalg.inv(f["A"])
    c = G / (G - 1) if small else 1.0
    return c * Ai @ _meat(f["u"], pairs, gid) @ Ai
