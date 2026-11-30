"""Benchmark: 10,000 within-block permutation refits.

Panel: 360 rows, 5,017 pairs (oracle perm_rows subset, 2 covariates).

Historical numbers from build plan step 2 (2026-11-17, same machine class):
  numpy_batched_median_s : 7.4
  numba_median_s         : 0.38 (average of 0.36 and 0.40)
  pim_R_s_extrap         : 75.0

Usage::

    taskset -c 0-3 nice -n 10 python bench/run.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from pimfast._numba import perm_fit_numba, perm_fit_numpy, gen_perms
from pimfast._pairs import within_pairs

FIXTURE = REPO / "tests" / "fixtures" / "oracle.json"
NPERM = 10000
SEED = 20261129
NRUNS = 3
CPU_COUNT = 4


def _load_data():
    oracle = json.loads(FIXTURE.read_text())
    panel = oracle["panel"]
    perm_rows = oracle["perm_rows"]
    block = np.array(panel["block"])[perm_rows]
    X = np.column_stack([
        np.array(panel["x1"])[perm_rows],
        np.array(panel["x2"])[perm_rows],
    ])
    Y = np.array(panel["y1"])[perm_rows]
    order = np.argsort(block, kind="stable")
    return X[order], Y[order], block[order]


def _time_numpy(X, Y, block, nperm, seed):
    times = []
    for r in range(NRUNS):
        t0 = time.perf_counter()
        perm_fit_numpy(X, Y, block, nperm, seed + r)
        times.append(time.perf_counter() - t0)
    return times


def _time_numba(X, Y, block, nperm, seed):
    # Warm up JIT on first call
    perm_fit_numba(X, Y, block, 10, seed=1)
    times = []
    for r in range(NRUNS):
        t0 = time.perf_counter()
        perm_fit_numba(X, Y, block, nperm, seed + r)
        times.append(time.perf_counter() - t0)
    return times


def main():
    X, Y, block = _load_data()
    pairs = within_pairs(block)
    n = len(Y)
    npairs = len(pairs)
    print(f"n={n}, npairs={npairs}, nperm={NPERM}, nruns={NRUNS}")

    print("Timing NumPy batched...")
    t_np = _time_numpy(X, Y, block, NPERM, SEED)
    med_np = float(np.median(t_np))
    print(f"  runs: {[f'{x:.2f}s' for x in t_np]}  median: {med_np:.2f}s")

    print("Timing Numba parallel...")
    t_nb = _time_numba(X, Y, block, NPERM, SEED)
    med_nb = float(np.median(t_nb))
    print(f"  runs: {[f'{x:.3f}s' for x in t_nb]}  median: {med_nb:.3f}s")

    # Historical numbers from build plan
    hist_np = 7.4
    hist_nb = 0.38
    pim_R_s_extrap = 75.0

    results = {
        "n": n,
        "npairs": npairs,
        "nperm": NPERM,
        "cpus": CPU_COUNT,
        "numpy_batched_runs_s": t_np,
        "numpy_batched_median_s": med_np,
        "numba_runs_s": t_nb,
        "numba_median_s": med_nb,
        "hist_numpy_batched_median_s": hist_np,
        "hist_numba_median_s": hist_nb,
        "pim_R_s_extrap": pim_R_s_extrap,
        "speedup_vs_R": round(pim_R_s_extrap / med_nb, 1),
        "bar_0_5s_pass_numba": med_nb <= 0.5,
    }

    out = HERE / "results.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nWrote {out}")
    print(f"Speedup vs R: {results['speedup_vs_R']}×")


if __name__ == "__main__":
    main()
