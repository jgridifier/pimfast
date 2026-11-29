"""Shared pytest fixtures."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def oracle():
    """Load the anonymized oracle fixture."""
    with open(FIXTURES / "oracle.json") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def panel_arrays(oracle):
    """Return (X_cols_dict, block, cluster) arrays from the oracle fixture."""
    p = oracle["panel"]
    block = np.array(p["block"])
    cluster = np.array(p["cluster"])
    xs = {col: np.array(p[col]) for col in p if col.startswith("x")}
    ys = {col: np.array(p[col]) for col in p if col.startswith("y")}
    return xs, ys, block, cluster


@pytest.fixture(scope="session")
def synthetic_panel_small():
    """Small synthetic panel: 20 blocks × 10 obs each = 200 rows, 5 clusters."""
    rng = np.random.default_rng(42)
    n_blocks, n_per_block, n_clusters = 10, 20, 20
    n = n_blocks * n_per_block
    block = np.repeat(np.arange(n_blocks), n_per_block)
    cluster = np.tile(np.arange(n_clusters), n // n_clusters)
    X = rng.standard_normal(n)
    Y = 0.4 * X + rng.standard_normal(n)
    return X, Y, block, cluster
