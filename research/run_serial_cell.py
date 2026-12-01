"""Run a single (G, T) P4 cell serially and append to p4_partial.json.

Usage:
    python research/run_serial_cell.py <G> <T>
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from pimfast._core import fit as _fit_core
from pimfast._pairs import within_pairs
from pimfast._vcov import vcov_jack

BETA_TRUE = math.log(0.6 / 0.4)
REPS = 500
Z_CRIT = 1.96
MASTER_SEED = 20261129
RESULTS_DIR = HERE / "results"


def panel(rng, beta, nf, nt):
    c = rng.normal(0, math.sqrt(0.6), nf)
    a = rng.normal(0, 1, nf)
    firm_list, block_list, x_list = [], [], []
    for t in range(nt):
        k = int(round(rng.integers(18, 36) * nf / 40))
        k = max(k, 2)
        s = np.sort(rng.choice(nf, k, replace=False))
        firm_list.extend(s.tolist())
        block_list.extend([t] * k)
        x_list.extend((c[s] + rng.normal(0, math.sqrt(0.4), k)).tolist())
    firm = np.array(firm_list, dtype=np.int64)
    block = np.array(block_list, dtype=np.int64)
    x = np.array(x_list, dtype=np.float64)
    y = beta * x + a[firm] + rng.normal(0, 1, len(x))
    return firm, block, x, y


def one_rep(G, T, r):
    rng = np.random.default_rng([MASTER_SEED, G, T, r])
    firm, block, x, y = panel(rng, BETA_TRUE, G, T)
    pairs = within_pairs(block)
    if len(pairs) == 0:
        return False
    try:
        f = _fit_core(x, y, pairs)
        se2 = vcov_jack(x, y, block, firm)[0, 0]
        if se2 <= 0:
            return False
        z = f["beta"][0] / math.sqrt(se2)
        return bool(abs(z) > Z_CRIT)
    except Exception:
        return False


def main():
    if len(sys.argv) != 3:
        print("Usage: python run_serial_cell.py <G> <T>")
        sys.exit(1)
    G = int(sys.argv[1])
    T = int(sys.argv[2])

    partial_path = RESULTS_DIR / "p4_partial.json"
    cells_done = {}
    if partial_path.exists():
        try:
            existing_cells = json.loads(partial_path.read_text()).get("cells", [])
            cells_done = {(c["G"], c["T"]): c for c in existing_cells}
        except Exception:
            pass

    if (G, T) in cells_done:
        print(f"G={G} T={T} already done (power={cells_done[(G,T)]['power']:.3f}), skipping.")
        return

    print(f"Running G={G} T={T} serially ({REPS} reps) ...", flush=True)
    t0 = time.time()
    n_rejected = 0
    for r in range(REPS):
        if one_rep(G, T, r):
            n_rejected += 1
        if (r + 1) % 100 == 0:
            print(f"  rep {r+1}/{REPS}", flush=True)
    elapsed = round(time.time() - t0, 1)
    power = round(n_rejected / REPS, 4)
    cell = {
        "G": G, "T": T, "reps": REPS,
        "n_ok": REPS, "n_rejected": n_rejected,
        "power": power, "seconds": elapsed,
    }
    print(f"  -> power={power:.3f}  ({elapsed} s)")

    cells_done[(G, T)] = cell
    G_GRID = [10, 20, 40, 80]
    T_GRID = [5, 10, 13]
    all_cells = [
        cells_done[(g, t)]
        for g in G_GRID for t in T_GRID
        if (g, t) in cells_done
    ]
    partial_path.write_text(json.dumps({"cells": all_cells}, indent=1))
    print(f"Saved to {partial_path}")


if __name__ == "__main__":
    main()
