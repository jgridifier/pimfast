"""Judging layer: diagnostics and null test."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ._fit import PimFit


@dataclass(frozen=True)
class Check:
    """A single diagnostic check result.

    Attributes
    ----------
    name:
        Machine-readable name.
    verdict:
        ``'pass'``, ``'warn'``, or ``'fail'``.
    value:
        Measured value.
    threshold:
        Reference threshold (or ``None`` if not applicable).
    reason:
        Human-readable explanation.
    """

    name: str
    verdict: str
    value: float
    threshold: float | None
    reason: str


@dataclass
class DiagReport:
    """Collection of diagnostic checks.

    Attributes
    ----------
    checks:
        List of :class:`Check` objects.
    """

    checks: list[Check] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """Worst verdict across all checks (``'fail'`` > ``'warn'`` > ``'pass'``)."""
        order = {"fail": 2, "warn": 1, "pass": 0}
        return max((c.verdict for c in self.checks), key=lambda v: order[v], default="pass")

    def to_dict(self) -> dict:
        """Serialise to a plain dict."""
        return {
            "verdict": self.verdict,
            "checks": [
                {
                    "name": c.name,
                    "verdict": c.verdict,
                    "value": c.value,
                    "threshold": c.threshold,
                    "reason": c.reason,
                }
                for c in self.checks
            ],
        }

    def __str__(self) -> str:
        lines = [f"DiagReport  verdict={self.verdict}"]
        for c in self.checks:
            thr = f" (threshold={c.threshold})" if c.threshold is not None else ""
            lines.append(f"  [{c.verdict:4s}] {c.name}: {c.value:.4g}{thr}  — {c.reason}")
        return "\n".join(lines)


@dataclass
class NullTestResult:
    """Result of a permutation null test.

    Attributes
    ----------
    kind:
        ``'within_block'`` or ``'cluster'``.
    pvalue:
        Two-sided p-value for ``beta[0] == 0``.
    nperm:
        Number of permutations used.
    verdict:
        ``'pass'`` (p > 0.05), ``'warn'`` (0.01 < p <= 0.05), or
        ``'fail'`` (p <= 0.01).
    reason:
        Human-readable explanation.
    beta_obs:
        Observed first-coefficient value.
    perm_betas:
        (nperm,) array of permuted first-coefficient values.
    """

    kind: str
    pvalue: float
    nperm: int
    verdict: str
    reason: str
    beta_obs: float
    perm_betas: NDArray


def _convergence_check(pimfit: "PimFit") -> Check:
    Z = pimfit._f["Z"]
    I = pimfit._f["I"]
    p = pimfit._f["p"]
    grad_max = float(np.max(np.abs(Z.T @ (I - p))))
    if not pimfit.converged:
        return Check(
            "convergence", "fail", grad_max, 1e-6,
            "Newton did not converge: max |gradient| >= 1e-6."
        )
    if grad_max < 1e-8:
        return Check("convergence", "pass", grad_max, 1e-8, "Newton converged.")
    if grad_max < 1e-6:
        # HEURISTIC: 1e-8/1e-6 thresholds are not from a study
        return Check(
            "convergence", "warn", grad_max, 1e-6,
            f"Newton converged but max |gradient| = {grad_max:.2e} in [1e-8, 1e-6) — inspect results."
        )
    return Check("convergence", "fail", grad_max, 1e-6,
                 f"Newton did not converge: max |gradient| = {grad_max:.2e}.")


def _separation_check(pimfit: "PimFit") -> Check:
    p = pimfit._f["p"]
    frac = float(np.mean((p < 0.01) | (p > 0.99)))
    if frac > 0.20:
        return Check("separation", "fail", frac, 0.20,
                     f"{frac:.1%} of fitted probs are near 0 or 1 — likely separation.")
    if frac > 0.05:
        return Check("separation", "warn", frac, 0.05,
                     f"{frac:.1%} of fitted probs are near 0 or 1 — possible separation.")
    return Check("separation", "pass", frac, 0.05, "No separation detected.")


def _tie_share_check(pimfit: "PimFit") -> Check:
    I = pimfit._f["I"]
    frac = float(np.mean(I == 0.5))
    if frac > 0.60:
        # HEURISTIC: 0.60 fail threshold is not from a study
        return Check("tie_share", "fail", frac, 0.60,
                     f"{frac:.1%} of pairs are ties — severely reduces power.")
    if frac > 0.30:
        # HEURISTIC: 0.30 warn threshold is not from a study
        return Check("tie_share", "warn", frac, 0.30,
                     f"{frac:.1%} of pairs are ties — may reduce power.")
    return Check("tie_share", "pass", frac, 0.30, f"Tie share {frac:.1%}.")


def _min_pairs_per_block_check(pimfit: "PimFit") -> Check:
    block = pimfit._block
    pairs = pimfit.pairs
    counts: dict[int, int] = {}
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        n_b = len(idx)
        counts[int(b)] = n_b * (n_b - 1) // 2
    min_pairs = int(min(counts.values())) if counts else 0
    if min_pairs < 3:
        return Check("min_pairs_per_block", "fail", float(min_pairs), 3.0,
                     f"Minimum pairs per block = {min_pairs} (need >= 3).")
    if min_pairs < 10:
        return Check("min_pairs_per_block", "warn", float(min_pairs), 10.0,
                     f"Minimum pairs per block = {min_pairs} (recommend >= 10).")
    return Check("min_pairs_per_block", "pass", float(min_pairs), 10.0,
                 f"Minimum pairs per block = {min_pairs}.")


def _n_clusters_check(pimfit: "PimFit") -> Check:
    if pimfit._cluster is None:
        return Check("n_clusters", "pass", float("nan"), None,
                     "No cluster variable supplied; check skipped.")
    G = pimfit.n_clusters or 0
    if G < 10:
        return Check("n_clusters", "fail", float(G), 10.0,
                     f"Only {G} clusters — variance estimate unreliable (need >= 10).")
    if G < 80:
        return Check("n_clusters", "warn", float(G), 80.0,
                     f"Only {G} clusters — below the 80 clusters needed for 80% power "
                     "at PI 0.60 on the P4 grid.")
    return Check("n_clusters", "pass", float(G), 80.0,
                 f"{G} clusters.")


def _se_ratio_check(pimfit: "PimFit") -> Check:
    if pimfit.vcov == "sandwich" or pimfit._cluster is None:
        return Check("se_ratio", "pass", float("nan"), None,
                     "se_ratio check skipped (sandwich or no cluster).")
    from ._core import vcov_sandwich
    se_firm_jack = pimfit.se
    vcov_sw = vcov_sandwich(pimfit._f, pimfit.pairs)
    se_sw = np.sqrt(np.diag(vcov_sw))
    # avoid division by zero
    with np.errstate(invalid="ignore"):
        ratio = float(np.max(se_firm_jack / np.where(se_sw > 0, se_sw, np.nan)))
    if np.isnan(ratio):
        return Check("se_ratio", "pass", float("nan"), None, "se_ratio: sandwich SE is zero.")
    if ratio > 2.0:
        # HEURISTIC: 2.0 fail threshold is not from a study
        return Check("se_ratio", "fail", ratio, 2.0,
                     f"max(cluster_se / sandwich_se) = {ratio:.2f} — strong cluster effects; "
                     "do not use vcov='sandwich'.")
    if ratio > 1.3:
        # HEURISTIC: 1.3 warn threshold is not from a study
        return Check("se_ratio", "warn", ratio, 1.3,
                     f"max(cluster_se / sandwich_se) = {ratio:.2f} — cluster effects matter; "
                     "do not use vcov='sandwich'.")
    return Check("se_ratio", "pass", ratio, 1.3,
                 f"max(cluster_se / sandwich_se) = {ratio:.2f}.")


def diagnostics(pimfit: "PimFit") -> DiagReport:
    """Run all diagnostic checks on a fitted model.

    Parameters
    ----------
    pimfit:
        A fitted :class:`~pimfast.PimFit` object.

    Returns
    -------
    :class:`DiagReport`
    """
    checks = [
        _convergence_check(pimfit),
        _separation_check(pimfit),
        _tie_share_check(pimfit),
        _min_pairs_per_block_check(pimfit),
        _n_clusters_check(pimfit),
        _se_ratio_check(pimfit),
    ]
    return DiagReport(checks=checks)


def null_test(
    pimfit: "PimFit",
    kind: str = "within_block",
    nperm: int = 10000,
    seed: int = 0,
) -> NullTestResult:
    """Permutation null test for ``beta[0] == 0``.

    Parameters
    ----------
    pimfit:
        A fitted :class:`~pimfast.PimFit` object.
    kind:
        ``'within_block'`` (default) — permute Y within each block.
        ``'cluster'`` — permute Y within each cluster.
    nperm:
        Number of permutations.
    seed:
        RNG seed.

    Returns
    -------
    :class:`NullTestResult`
    """
    beta_obs = float(pimfit.beta[0])

    if kind == "within_block":
        # Use Numba backend for speed (logit only); fall back to NumPy
        if pimfit.link == "logit":
            try:
                from ._numba import perm_fit_numba
                perm_betas_all = perm_fit_numba(
                    pimfit._X, pimfit._Y, pimfit._block, nperm, seed
                )
            except (ImportError, Exception):
                from ._numba import perm_fit_numpy
                perm_betas_all = perm_fit_numpy(
                    pimfit._X, pimfit._Y, pimfit._block, nperm, seed
                )
        else:
            from ._numba import perm_fit_numpy
            perm_betas_all = perm_fit_numpy(
                pimfit._X, pimfit._Y, pimfit._block, nperm, seed
            )
        perm_betas = perm_betas_all[:, 0]
    elif kind == "cluster":
        if pimfit._cluster is None:
            raise ValueError("kind='cluster' requires a cluster variable.")
        rng = np.random.default_rng(seed)
        perm_betas = _cluster_perm(pimfit, rng, nperm)
    else:
        raise ValueError(f"kind must be 'within_block' or 'cluster', got {kind!r}")

    pvalue = float(np.mean(np.abs(perm_betas) >= abs(beta_obs)))
    if pvalue > 0.05:
        verdict = "pass"
        reason = f"p = {pvalue:.3f} > 0.05; no evidence against the null."
    elif pvalue > 0.01:
        verdict = "warn"
        reason = f"p = {pvalue:.3f} in (0.01, 0.05]; marginal evidence against the null."
    else:
        verdict = "fail"
        reason = f"p = {pvalue:.4f} <= 0.01; strong evidence against the null (H0: beta[0]=0)."

    return NullTestResult(
        kind=kind,
        pvalue=pvalue,
        nperm=nperm,
        verdict=verdict,
        reason=reason,
        beta_obs=beta_obs,
        perm_betas=perm_betas,
    )


def _cluster_perm(pimfit: "PimFit", rng: np.random.Generator, nperm: int) -> NDArray:
    """Permute Y within each cluster (across all blocks in the cluster)."""
    from ._core import fit as _fit_core
    from ._pairs import within_pairs

    cluster = pimfit._cluster
    block = pimfit._block
    X = pimfit._X
    Y = pimfit._Y
    pairs = pimfit.pairs

    clusters = np.unique(cluster)
    perm_betas = np.empty(nperm)
    for r in range(nperm):
        Yp = Y.copy()
        for c in clusters:
            idx = np.flatnonzero(cluster == c)
            Yp[idx] = rng.permutation(Y[idx])
        # refit with permuted Y
        result = _fit_core(X, Yp, pairs, link=pimfit.link)
        perm_betas[r] = result["beta"][0]
    return perm_betas
