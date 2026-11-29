"""Tests for variance estimators: sandwich, firm, firm_jack, identity check."""
from __future__ import annotations

import numpy as np
import pytest

import pimfast
from pimfast._core import fit as _fit_core, vcov_sandwich, vcov_firm
from pimfast._vcov import vcov_jack
from pimfast._pairs import within_pairs


def _make_panel(seed=0, n_blocks=10, n_per_block=20, n_clusters=8):
    rng = np.random.default_rng(seed)
    n = n_blocks * n_per_block
    block = np.repeat(np.arange(n_blocks), n_per_block)
    cluster = np.tile(np.arange(n_clusters), n // n_clusters)
    X = rng.standard_normal(n)
    Y = 0.4 * X + rng.standard_normal(n)
    return X, Y, block, cluster


def test_sandwich_shape():
    X, Y, block, cluster = _make_panel()
    pairs = within_pairs(block)
    f = _fit_core(X, Y, pairs)
    V = vcov_sandwich(f, pairs)
    assert V.shape == (1, 1)
    assert V[0, 0] > 0


def test_firm_shape():
    X, Y, block, cluster = _make_panel()
    pairs = within_pairs(block)
    f = _fit_core(X, Y, pairs)
    V = vcov_firm(f, pairs, cluster)
    assert V.shape == (1, 1)
    assert V[0, 0] > 0


def test_firm_jack_shape():
    X, Y, block, cluster = _make_panel()
    V = vcov_jack(X, Y, block, cluster)
    assert V.shape == (1, 1)
    assert V[0, 0] > 0


def test_identity_firm_vs_sandwich():
    """vcov_firm(cluster=arange(n), small=False) == vcov_sandwich to 1e-10."""
    X, Y, block, cluster = _make_panel()
    pairs = within_pairs(block)
    f = _fit_core(X, Y, pairs)
    n = len(Y)
    V_firm = vcov_firm(f, pairs, np.arange(n), small=False)
    V_sw = vcov_sandwich(f, pairs)
    np.testing.assert_allclose(V_firm, V_sw, atol=1e-10, rtol=0,
                                err_msg="vcov_firm(arange(n),small=False) != vcov_sandwich")


def test_identity_multivariate():
    """Identity holds for k=2 covariates."""
    rng = np.random.default_rng(7)
    n = 100
    block = np.repeat(np.arange(5), 20)
    X = rng.standard_normal((n, 2))
    Y = X @ np.array([0.3, -0.2]) + rng.standard_normal(n)
    pairs = within_pairs(block)
    f = _fit_core(X, Y, pairs)
    V_firm = vcov_firm(f, pairs, np.arange(n), small=False)
    V_sw = vcov_sandwich(f, pairs)
    np.testing.assert_allclose(V_firm, V_sw, atol=1e-10, rtol=0)


def test_firm_jack_requires_2_clusters():
    rng = np.random.default_rng(1)
    n = 40
    block = np.repeat(np.arange(4), 10)
    X = rng.standard_normal(n)
    Y = rng.standard_normal(n)
    # Only 1 cluster
    cluster = np.zeros(n, dtype=int)
    with pytest.raises(ValueError, match="at least 2 clusters"):
        vcov_jack(X, Y, block, cluster)


def test_pimfit_vcov_firm():
    X, Y, block, cluster = _make_panel()
    result = pimfast.fit(X, Y, block, cluster=cluster, vcov="firm")
    assert result.vcov == "firm"
    assert result.se.shape == (1,)
    assert result.se[0] > 0


def test_pimfit_vcov_sandwich():
    X, Y, block, cluster = _make_panel()
    result = pimfast.fit(X, Y, block, vcov="sandwich")
    assert result.vcov == "sandwich"
    assert result.se[0] > 0


def test_pimfit_vcov_firm_jack():
    X, Y, block, cluster = _make_panel()
    result = pimfast.fit(X, Y, block, cluster=cluster, vcov="firm_jack")
    assert result.vcov == "firm_jack"
    assert result.se[0] > 0


def test_pimfit_firm_jack_fallback_warning():
    """firm_jack without cluster emits a warning and falls back to sandwich."""
    X, Y, block, _ = _make_panel()
    with pytest.warns(UserWarning, match="falling back"):
        pimfast.fit(X, Y, block, vcov="firm_jack")


def test_firm_requires_cluster():
    X, Y, block, _ = _make_panel()
    with pytest.raises(ValueError, match="requires cluster"):
        pimfast.fit(X, Y, block, vcov="firm")
