"""pimfast — fast probabilistic index models with cluster-robust inference.

Quick start::

    import numpy as np
    import pimfast

    rng = np.random.default_rng(42)
    n = 200
    block = np.repeat(np.arange(10), 20)
    cluster = rng.integers(0, 20, n)
    X = rng.standard_normal(n)
    Y = 0.4 * X + rng.standard_normal(n)

    result = pimfast.fit(X, Y, block, cluster=cluster)
    print(result.summary())
"""
from __future__ import annotations

from ._pairs import within_pairs
from ._core import fit as _fit_core, pseudo, vcov_sandwich, vcov_firm
from ._vcov import vcov_jack
from ._fit import PimFit, fit
from ._diag import Check, DiagReport, NullTestResult, diagnostics, null_test

__version__ = "0.1.0"

__all__ = [
    "fit",
    "PimFit",
    "within_pairs",
    "pseudo",
    "vcov_sandwich",
    "vcov_firm",
    "vcov_jack",
    "Check",
    "DiagReport",
    "NullTestResult",
    "diagnostics",
    "null_test",
    "__version__",
]
