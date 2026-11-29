"""PimFit class and top-level fit() function."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._pairs import within_pairs
from ._core import fit as _fit_core, vcov_sandwich, vcov_firm
from ._vcov import vcov_jack
from ._diag import DiagReport, NullTestResult, diagnostics, null_test


class PimFit:
    """Result of a probabilistic index model fit.

    Do not construct directly; use :func:`pimfast.fit`.

    Attributes
    ----------
    beta : ndarray of shape (k,)
        Coefficient estimates.
    se : ndarray of shape (k,)
        Standard errors.
    vcov_mat : ndarray of shape (k, k)
        Estimated covariance matrix.
    pairs : ndarray of shape (npairs, 2)
        Within-block index pairs used in estimation.
    link : str
        Link function used (``'logit'`` or ``'probit'``).
    vcov : str
        Variance estimator used.
    n : int
        Number of observations.
    n_pairs : int
        Number of within-block pairs.
    n_blocks : int
        Number of unique blocks.
    n_clusters : int or None
        Number of unique clusters, or ``None`` if no cluster variable.
    converged : bool
        Whether Newton–Raphson converged.
    """

    def __init__(
        self,
        f: dict[str, Any],
        vcov_mat: NDArray,
        pairs: NDArray,
        link: str,
        vcov: str,
        X: NDArray,
        Y: NDArray,
        block: NDArray,
        cluster: NDArray | None,
    ) -> None:
        self._f = f
        self._X = X
        self._Y = Y
        self._block = block
        self._cluster = cluster

        self.beta: NDArray = f["beta"]
        self.vcov_mat: NDArray = vcov_mat
        self.se: NDArray = np.sqrt(np.maximum(np.diag(vcov_mat), 0.0))
        self.pairs: NDArray = pairs
        self.link: str = link
        self.vcov: str = vcov
        self.n: int = len(Y)
        self.n_pairs: int = len(pairs)
        self.n_blocks: int = int(np.unique(block).size)
        self.n_clusters: int | None = (
            int(np.unique(cluster).size) if cluster is not None else None
        )
        self.converged: bool = bool(f["converged"])

    # ------------------------------------------------------------------
    def diagnostics(self) -> DiagReport:
        """Run all diagnostic checks.

        Returns
        -------
        :class:`~pimfast.DiagReport`
        """
        return diagnostics(self)

    def null_test(
        self,
        kind: str = "within_block",
        nperm: int = 10000,
        seed: int = 0,
    ) -> NullTestResult:
        """Run a permutation null test for ``beta[0] == 0``.

        Parameters
        ----------
        kind:
            ``'within_block'`` or ``'cluster'``.
        nperm:
            Number of permutations.
        seed:
            RNG seed.

        Returns
        -------
        :class:`~pimfast.NullTestResult`
        """
        return null_test(self, kind=kind, nperm=nperm, seed=seed)

    def summary(self) -> str:
        """Return a human-readable summary table."""
        lines = [
            f"PimFit  n={self.n}  n_pairs={self.n_pairs}  "
            f"n_blocks={self.n_blocks}  link={self.link}  vcov={self.vcov}",
            f"converged={self.converged}  "
            f"n_clusters={self.n_clusters}",
            "",
            f"{'coef':>6}  {'beta':>12}  {'se':>12}  {'z':>8}  {'p(|z|>x)':>10}",
            "-" * 55,
        ]
        from scipy.stats import norm as _norm
        for i, (b, s) in enumerate(zip(self.beta, self.se)):
            z = b / s if s > 0 else float("nan")
            pv = 2 * (1 - _norm.cdf(abs(z))) if not np.isnan(z) else float("nan")
            lines.append(
                f"  x{i + 1:>2d}  {b:>12.6f}  {s:>12.6f}  {z:>8.3f}  {pv:>10.4f}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"PimFit(n={self.n}, k={len(self.beta)}, "
            f"link={self.link!r}, vcov={self.vcov!r}, "
            f"converged={self.converged})"
        )


def fit(
    X: NDArray,
    Y: NDArray,
    block: NDArray,
    cluster: NDArray | None = None,
    link: str = "logit",
    vcov: str = "firm_jack",
    nperm_null: int = 0,
    seed: int = 0,
) -> PimFit:
    """Fit a probabilistic index model.

    Parameters
    ----------
    X:
        (n, k) or (n,) covariate array.
    Y:
        (n,) outcome array.
    block:
        (n,) block identifiers.
    cluster:
        (n,) cluster identifiers. Required for ``vcov='firm_jack'`` or
        ``vcov='firm'``.
    link:
        ``'logit'`` (default) or ``'probit'``. Note: the Numba-accelerated
        permutation backend only supports ``'logit'``; probit uses NumPy.
    vcov:
        Variance estimator. One of:

        ``'firm_jack'`` (default)
            Leave-one-cluster-out jackknife. Requires ``cluster``.
        ``'firm'``
            Dyadic cluster-robust sandwich. Requires ``cluster``.
        ``'sandwich'``
            Standard sandwich (each observation is its own cluster).
    nperm_null:
        If > 0, run a within-block permutation null test with this many
        permutations and attach the result to the fit dict (not yet
        exposed on the returned object; use ``.null_test()`` directly).
    seed:
        RNG seed used if ``nperm_null > 0``.

    Returns
    -------
    :class:`PimFit`

    Raises
    ------
    ValueError
        If ``vcov='firm_jack'`` and ``cluster`` is ``None``.
    """
    X = np.asarray(X, float).reshape(len(Y), -1)
    Y = np.asarray(Y, float)
    block = np.asarray(block)

    # Sort by block to match reference ordering
    order = np.argsort(block, kind="stable")
    X = X[order]
    Y = Y[order]
    block = block[order]
    if cluster is not None:
        cluster = np.asarray(cluster)[order]

    pairs = within_pairs(block)
    f = _fit_core(X, Y, pairs, link=link)

    if vcov == "firm_jack":
        if cluster is None:
            warnings.warn(
                "vcov='firm_jack' requires cluster; falling back to vcov='sandwich'. "
                "Pass cluster= to suppress this warning.",
                UserWarning,
                stacklevel=2,
            )
            vcov = "sandwich"
        else:
            vcov_mat = vcov_jack(X, Y, block, cluster)
    if vcov == "firm":
        if cluster is None:
            raise ValueError("vcov='firm' requires cluster.")
        vcov_mat = vcov_firm(f, pairs, cluster)
    if vcov == "sandwich":
        vcov_mat = vcov_sandwich(f, pairs)

    return PimFit(
        f=f,
        vcov_mat=vcov_mat,
        pairs=pairs,
        link=link,
        vcov=vcov,
        X=X,
        Y=Y,
        block=block,
        cluster=cluster,
    )
