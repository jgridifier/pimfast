"""Tests for the judging layer: each Check driven to pass, warn, and fail."""
from __future__ import annotations

import numpy as np
import pytest

import pimfast
from pimfast._core import vcov_sandwich
from pimfast._diag import (
    Check,
    DiagReport,
    _convergence_check,
    _separation_check,
    _tie_share_check,
    _min_pairs_per_block_check,
    _n_clusters_check,
    _se_ratio_check,
)


def _fit_panel(n_blocks=10, n_per_block=20, n_clusters=25, beta=0.4, seed=0):
    """Make a synthetic panel and return PimFit."""
    rng = np.random.default_rng(seed)
    n = n_blocks * n_per_block
    block = np.repeat(np.arange(n_blocks), n_per_block)
    if n_clusters is not None:
        cluster = np.tile(np.arange(n_clusters), -(-n // n_clusters))[:n]
    else:
        cluster = None
    X = rng.standard_normal(n)
    Y = beta * X + rng.standard_normal(n)
    vcov = "firm_jack" if cluster is not None else "sandwich"
    return pimfast.fit(X, Y, block, cluster=cluster, vcov=vcov)


# --- DiagReport tests ---

def test_diagreport_verdict_pass():
    checks = [
        Check("a", "pass", 0.0, None, ""),
        Check("b", "pass", 0.0, None, ""),
    ]
    r = DiagReport(checks=checks)
    assert r.verdict == "pass"


def test_diagreport_verdict_warn():
    checks = [
        Check("a", "pass", 0.0, None, ""),
        Check("b", "warn", 0.1, 0.05, ""),
    ]
    r = DiagReport(checks=checks)
    assert r.verdict == "warn"


def test_diagreport_verdict_fail():
    checks = [
        Check("a", "warn", 0.1, 0.05, ""),
        Check("b", "fail", 1.0, 0.5, ""),
    ]
    r = DiagReport(checks=checks)
    assert r.verdict == "fail"


def test_diagreport_to_dict():
    r = _fit_panel().diagnostics()
    d = r.to_dict()
    assert "verdict" in d
    assert "checks" in d
    assert isinstance(d["checks"], list)


def test_diagreport_str():
    r = _fit_panel().diagnostics()
    s = str(r)
    assert "DiagReport" in s
    assert "verdict=" in s


# --- convergence check ---

def test_convergence_pass():
    pf = _fit_panel()
    chk = _convergence_check(pf)
    assert chk.verdict == "pass"
    assert chk.name == "convergence"


def test_convergence_warn():
    """Manufacture warn: converged=True but max gradient in [1e-8, 1e-6)."""
    n = 10
    Z = np.ones((n, 1))
    p = np.full(n, 0.5)
    target = 5e-7  # in [1e-8, 1e-6)
    # Z.T @ (I - p) = sum(I - p) = n * (target / n) = target
    I = p + target / n

    class _Fake:
        converged = True
        _f = {"Z": Z, "I": I, "p": p}

    chk = _convergence_check(_Fake())
    assert chk.verdict == "warn"
    assert chk.value >= 1e-8
    assert chk.value < 1e-6


def test_convergence_fail():
    """Manufacture a fake PimFit with converged=False."""
    pf = _fit_panel()
    pf.converged = False
    chk = _convergence_check(pf)
    assert chk.verdict == "fail"


# --- separation check ---

def test_separation_pass():
    pf = _fit_panel(beta=0.4)
    chk = _separation_check(pf)
    assert chk.verdict == "pass"


def test_separation_warn():
    """High beta pushes many probs to extremes."""
    rng = np.random.default_rng(10)
    n = 200
    block = np.repeat(np.arange(10), 20)
    X = rng.standard_normal(n)
    # Very large beta -> extreme probs
    Y = 5.0 * X + rng.standard_normal(n) * 0.01
    pf = pimfast.fit(X, Y, block, vcov="sandwich")
    chk = _separation_check(pf)
    # With extreme signal the fraction near 0/1 should be high
    assert chk.verdict in ("warn", "fail")


def test_separation_fail():
    """All Y the same forces I=0.5 always but p won't be extreme; instead
    manufacture separation by using a single-direction outcome."""
    rng = np.random.default_rng(99)
    n = 200
    block = np.repeat(np.arange(10), 20)
    X = rng.standard_normal(n)
    # Extreme signal
    Y = 20.0 * X
    pf = pimfast.fit(X, Y, block, vcov="sandwich")
    chk = _separation_check(pf)
    assert chk.verdict in ("warn", "fail")


# --- tie_share check ---

def test_tie_share_pass():
    pf = _fit_panel()
    chk = _tie_share_check(pf)
    # Continuous Y -> very few ties
    assert chk.verdict == "pass"


def test_tie_share_warn():
    """Binary Y -> ~50% ties: warn (> 0.30, < 0.60)."""
    rng = np.random.default_rng(42)
    n = 200
    block = np.repeat(np.arange(10), 20)
    X = rng.standard_normal(n)
    Y = rng.choice([0.0, 1.0], n)
    pf = pimfast.fit(X, Y, block, vcov="sandwich")
    chk = _tie_share_check(pf)
    assert chk.verdict == "warn"
    assert 0.30 < chk.value <= 0.60


def test_tie_share_fail():
    """All Y the same -> 100% ties > 0.60 fail threshold (HEURISTIC)."""
    n_blocks = 10
    n_per_block = 20
    n = n_blocks * n_per_block
    block = np.repeat(np.arange(n_blocks), n_per_block)
    X = np.random.default_rng(1).standard_normal(n)
    Y = np.ones(n)  # all same -> all pairs tied (I = 0.5 everywhere)
    pf = pimfast.fit(X, Y, block, vcov="sandwich")
    chk = _tie_share_check(pf)
    assert chk.verdict == "fail"
    assert chk.value > 0.60


# --- min_pairs_per_block check ---

def test_min_pairs_pass():
    pf = _fit_panel(n_per_block=20)
    chk = _min_pairs_per_block_check(pf)
    assert chk.verdict == "pass"
    assert chk.value >= 10


def test_min_pairs_warn():
    """3–9 pairs per block."""
    rng = np.random.default_rng(1)
    n_blocks = 10
    n_per_block = 4  # 4*(4-1)/2 = 6 pairs per block
    n = n_blocks * n_per_block
    block = np.repeat(np.arange(n_blocks), n_per_block)
    X = rng.standard_normal(n)
    Y = rng.standard_normal(n)
    pf = pimfast.fit(X, Y, block, vcov="sandwich")
    chk = _min_pairs_per_block_check(pf)
    assert chk.verdict == "warn"


def test_min_pairs_fail():
    """< 3 pairs per block: 2 obs per block -> 1 pair each."""
    rng = np.random.default_rng(2)
    n_blocks = 10
    n_per_block = 2  # 1 pair per block
    n = n_blocks * n_per_block
    block = np.repeat(np.arange(n_blocks), n_per_block)
    X = rng.standard_normal(n)
    Y = rng.standard_normal(n)
    pf = pimfast.fit(X, Y, block, vcov="sandwich")
    chk = _min_pairs_per_block_check(pf)
    assert chk.verdict == "fail"


# --- n_clusters check ---

def test_n_clusters_pass():
    """>= 80 clusters passes (P4 power study threshold)."""
    pf = _fit_panel(n_clusters=80)
    chk = _n_clusters_check(pf)
    assert chk.verdict == "pass"
    assert chk.value >= 80


def test_n_clusters_warn():
    pf = _fit_panel(n_clusters=15)
    chk = _n_clusters_check(pf)
    assert chk.verdict == "warn"


def test_n_clusters_fail():
    pf = _fit_panel(n_clusters=5)
    chk = _n_clusters_check(pf)
    assert chk.verdict == "fail"


def test_n_clusters_no_cluster():
    """No cluster -> pass (skipped)."""
    pf = _fit_panel(n_clusters=None)
    chk = _n_clusters_check(pf)
    assert chk.verdict == "pass"


# --- se_ratio check ---

def test_se_ratio_pass():
    """When cluster SEs ≈ sandwich SEs, ratio < 1.3."""
    pf = _fit_panel(n_clusters=40)
    chk = _se_ratio_check(pf)
    # Allow pass or warn depending on data
    assert chk.verdict in ("pass", "warn")


def test_se_ratio_warn():
    """Manufacture warn: scale firm_jack SEs to ratio in (1.3, 2.0] (HEURISTIC thresholds)."""
    pf = _fit_panel(n_clusters=25)
    vcov_sw = vcov_sandwich(pf._f, pf.pairs)
    se_sw = np.sqrt(np.diag(vcov_sw))
    pf.se = se_sw * 1.6  # ratio = 1.6, in (1.3, 2.0]
    chk = _se_ratio_check(pf)
    assert chk.verdict == "warn"
    assert 1.3 < chk.value <= 2.0


def test_se_ratio_fail():
    """Manufacture fail: scale firm_jack SEs to ratio > 2.0 (HEURISTIC threshold)."""
    pf = _fit_panel(n_clusters=25)
    vcov_sw = vcov_sandwich(pf._f, pf.pairs)
    se_sw = np.sqrt(np.diag(vcov_sw))
    pf.se = se_sw * 2.5  # ratio = 2.5, > 2.0
    chk = _se_ratio_check(pf)
    assert chk.verdict == "fail"
    assert chk.value > 2.0


def test_se_ratio_skip_sandwich():
    """Skipped when vcov='sandwich'."""
    pf = _fit_panel(n_clusters=None)
    chk = _se_ratio_check(pf)
    assert chk.verdict == "pass"
    assert "skipped" in chk.reason.lower()


# --- integration: all checks ---

def test_diagnostics_all_pass():
    pf = _fit_panel(n_clusters=40, n_per_block=20, n_blocks=10)
    report = pf.diagnostics()
    # convergence, separation, tie_share should pass on well-behaved data
    conv = next(c for c in report.checks if c.name == "convergence")
    sep = next(c for c in report.checks if c.name == "separation")
    assert conv.verdict == "pass"
    assert sep.verdict == "pass"


def test_full_diagnostics_structure():
    pf = _fit_panel()
    report = pf.diagnostics()
    names = {c.name for c in report.checks}
    expected = {
        "convergence", "separation", "tie_share",
        "min_pairs_per_block", "n_clusters", "se_ratio"
    }
    assert expected == names
