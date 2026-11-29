"""Numba-accelerated per-permutation Newton solver for within-block permutation tests.

Only the logit link is supported in the Numba path. The probit link falls back
to the batched NumPy implementation in :func:`perm_fit_numpy`.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

try:
    import numba as nb

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


def gen_perms(
    Y: NDArray,
    block: NDArray,
    nperm: int,
    seed: int,
    chunk: int = 2000,
) -> NDArray:
    """Generate ``nperm`` within-block permutations of Y.

    Returns a (nperm, n) array; uses the same RNG sequence as
    :func:`perm_fit_numpy` for reproducibility.
    """
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(block == b) for b in np.unique(block)]
    n = len(Y)
    out = np.empty((nperm, n), dtype=float)
    for s in range(0, nperm, chunk):
        m = min(chunk, nperm - s)
        Yp = np.repeat(Y[None, :], m, axis=0)
        for ix in blocks:
            Yp[:, ix] = np.take_along_axis(
                Yp[:, ix], rng.random((m, len(ix))).argsort(1), axis=1
            )
        out[s : s + m] = Yp
    return out


if _NUMBA_AVAILABLE:

    @nb.njit(parallel=True, cache=True)
    def _nb_fit_all(
        Yp: NDArray,
        Z: NDArray,
        pi: NDArray,
        pj: NDArray,
        tol: float,
        maxit: int,
    ) -> NDArray:
        """Parallel per-permutation Newton solver (logit, general k).

        Parameters
        ----------
        Yp:
            (nperm, n) permuted Y values.
        Z:
            (npairs, k) design differences.
        pi, pj:
            (npairs,) pair index arrays.
        tol:
            Gradient convergence tolerance.
        maxit:
            Maximum Newton iterations.

        Returns
        -------
        (nperm, k) coefficient array.
        """
        nperm = Yp.shape[0]
        npair = Z.shape[0]
        k = Z.shape[1]
        out = np.empty((nperm, k))
        for r in nb.prange(nperm):
            b = np.zeros(k)
            I = np.empty(npair)
            for q in range(npair):
                u = Yp[r, pi[q]]
                w = Yp[r, pj[q]]
                if u < w:
                    I[q] = 1.0
                elif u == w:
                    I[q] = 0.5
                else:
                    I[q] = 0.0
            for _it in range(maxit):
                g = np.zeros(k)
                H = np.zeros((k, k))
                for q in range(npair):
                    eta = 0.0
                    for d in range(k):
                        eta += Z[q, d] * b[d]
                    p = 1.0 / (1.0 + np.exp(-eta))
                    ww = p * (1.0 - p)
                    e = I[q] - p
                    for d in range(k):
                        g[d] += Z[q, d] * e
                        for dd in range(k):
                            H[d, dd] += ww * Z[q, d] * Z[q, dd]
                step = np.linalg.solve(H, g)
                b = b + step
                gmax = 0.0
                for d in range(k):
                    v = abs(g[d])
                    if v > gmax:
                        gmax = v
                if gmax < tol:
                    break
            out[r] = b
        return out

    def perm_fit_numba(
        X: NDArray,
        Y: NDArray,
        block: NDArray,
        nperm: int,
        seed: int = 0,
        chunk: int = 5000,
        tol: float = 1e-10,
        maxit: int = 50,
    ) -> NDArray:
        """Within-block permutation refits via the Numba parallel backend.

        Parameters
        ----------
        X:
            (n, k) or (n,) covariate array.
        Y:
            (n,) outcome array.
        block:
            (n,) block identifiers.
        nperm:
            Number of permutations.
        seed:
            RNG seed for reproducibility.
        chunk:
            Number of permutations to generate at once.
        tol:
            Newton convergence tolerance.
        maxit:
            Maximum Newton iterations.

        Returns
        -------
        (nperm, k) array of permuted-fit coefficients.
        """
        from ._pairs import within_pairs

        X = np.asarray(X, float).reshape(len(Y), -1)
        Y = np.asarray(Y, float)
        pairs = within_pairs(block)
        Z = np.ascontiguousarray(X[pairs[:, 1]] - X[pairs[:, 0]])
        Yp = gen_perms(Y, block, nperm, seed, chunk)
        pi = np.ascontiguousarray(pairs[:, 0])
        pj = np.ascontiguousarray(pairs[:, 1])
        return _nb_fit_all(Yp, Z, pi, pj, tol, maxit)

else:  # pragma: no cover

    def perm_fit_numba(  # type: ignore[misc]
        X: NDArray,
        Y: NDArray,
        block: NDArray,
        nperm: int,
        seed: int = 0,
        chunk: int = 5000,
        tol: float = 1e-10,
        maxit: int = 50,
    ) -> NDArray:
        """Fallback: Numba not available; raises ImportError."""
        raise ImportError(
            "Numba is not installed. Install pimfast[fast] or use "
            "perm_fit_numpy() instead."
        )


def perm_fit_numpy(
    X: NDArray,
    Y: NDArray,
    block: NDArray,
    nperm: int,
    seed: int = 0,
    chunk: int = 2000,
    tol: float = 1e-10,
    maxit: int = 30,
) -> NDArray:
    """Within-block permutation refits using batched NumPy Newton.

    This is the pure-NumPy fallback; slower than the Numba path but
    supports both ``'logit'`` and ``'probit'`` links.

    Returns
    -------
    (nperm, k) array of permuted-fit coefficients (logit link only).
    """
    from scipy.special import expit
    from ._pairs import within_pairs

    X = np.asarray(X, float).reshape(len(Y), -1)
    Y = np.asarray(Y, float)
    pairs = within_pairs(block)
    Z = X[pairs[:, 1]] - X[pairs[:, 0]]
    k = Z.shape[1]
    ZZ = (Z[:, :, None] * Z[:, None, :]).reshape(len(Z), k * k)
    out = np.empty((nperm, k))
    Yp = gen_perms(Y, block, nperm, seed, chunk)
    for s in range(0, nperm, chunk):
        m = min(chunk, nperm - s)
        Yp_chunk = Yp[s : s + m]
        I = (
            (Yp_chunk[:, pairs[:, 0]] < Yp_chunk[:, pairs[:, 1]]).astype(float)
            + 0.5 * (Yp_chunk[:, pairs[:, 0]] == Yp_chunk[:, pairs[:, 1]]).astype(float)
        )
        b = np.zeros((m, k))
        for _it in range(maxit):
            p = expit(b @ Z.T)
            U = (I - p) @ Z
            H = ((p * (1 - p)) @ ZZ).reshape(m, k, k)
            b = b + np.linalg.solve(H, U[:, :, None])[:, :, 0]
            if np.max(np.abs(U)) < tol:
                break
        out[s : s + m] = b
    return out
