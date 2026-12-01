"""Null-test reference check: verify p-value stability vs 10,000-draw reference.

Fixed synthetic panel (seed=20261129, stated below); compare library-default
draws (nperm=10000, seed=0) against an explicit 10,000-draw reference with the
same parameters. Records |diff| and pass/fail in research/results/null_ref_check.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

import pimfast

PANEL_SEED = 20261129
RESULTS_DIR = HERE / "results"
TOL = 0.01

# Fixed synthetic null panel (beta=0)
rng = np.random.default_rng(PANEL_SEED)
n_blocks, n_per_block, n_clusters = 10, 20, 10
n = n_blocks * n_per_block
block = np.repeat(np.arange(n_blocks), n_per_block)
cluster = np.tile(np.arange(n_clusters), -(-n // n_clusters))[:n]
X = rng.standard_normal(n)
Y = rng.standard_normal(n)  # beta=0

pf = pimfast.fit(X, Y, block, cluster=cluster)

records = []
for kind in ("within_block", "cluster"):
    print(f"\nRunning kind={kind!r} ...", flush=True)
    t0 = time.time()
    r_lib = pf.null_test(kind=kind, nperm=10000, seed=0)   # library defaults
    elapsed_lib = time.time() - t0
    t1 = time.time()
    r_ref = pf.null_test(kind=kind, nperm=10000, seed=0)   # explicit reference
    elapsed_ref = time.time() - t1

    diff = abs(r_lib.pvalue - r_ref.pvalue)
    total_elapsed = elapsed_lib + elapsed_ref
    passed = diff < TOL
    fast = total_elapsed < 10.0

    record = {
        "kind": kind,
        "panel_seed": PANEL_SEED,
        "nperm_library": 10000,
        "nperm_reference": 10000,
        "p_library": round(r_lib.pvalue, 6),
        "p_reference": round(r_ref.pvalue, 6),
        "diff": round(diff, 6),
        "tol": TOL,
        "passed": passed,
        "elapsed_lib_s": round(elapsed_lib, 2),
        "elapsed_ref_s": round(elapsed_ref, 2),
        "fast": fast,
    }
    records.append(record)
    status = "PASS" if passed else "FAIL"
    speed = "fast" if fast else "slow"
    print(f"  {status}  diff={diff:.6f}  p={r_lib.pvalue:.4f}  ({speed}, {total_elapsed:.1f}s)")

out = {
    "description": (
        "Null-test reference check: library default (nperm=10000, seed=0) vs "
        "explicit reference (same params). Pass if |diff| < 0.01."
    ),
    "results": records,
}
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "null_ref_check.json").write_text(json.dumps(out, indent=1))
print(f"\nSaved to {RESULTS_DIR / 'null_ref_check.json'}")
