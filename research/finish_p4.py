"""Run the two remaining P4 cells (G=80 T=10, T=13) with Pool(8).

Appends to p4_partial.json and writes final p4_results.json + power_table.csv.
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing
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
G_GRID = [10, 20, 40, 80]
T_GRID = [5, 10, 13]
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


def _rep_wrapper(args):
    G, T, r = args
    return one_rep(G, T, r)


def run_cell(G, T):
    t0 = time.time()
    args = [(G, T, r) for r in range(REPS)]
    with multiprocessing.Pool(8) as pool:
        results = pool.map(_rep_wrapper, args, chunksize=25)
    n_rejected = sum(1 for r in results if r)
    elapsed = round(time.time() - t0, 1)
    power = round(n_rejected / REPS, 4)
    return {"G": G, "T": T, "reps": REPS, "n_ok": REPS,
            "n_rejected": n_rejected, "power": power, "seconds": elapsed}


def main():
    partial_path = RESULTS_DIR / "p4_partial.json"
    cells_done = {}
    if partial_path.exists():
        try:
            cells_done = {
                (c["G"], c["T"]): c
                for c in json.loads(partial_path.read_text()).get("cells", [])
            }
            print(f"Loaded {len(cells_done)} cached cells.")
        except Exception:
            pass

    all_cells = []
    for G in G_GRID:
        for T in T_GRID:
            if (G, T) in cells_done:
                all_cells.append(cells_done[(G, T)])
                print(f"  skip G={G} T={T} power={cells_done[(G,T)]['power']:.3f}")
            else:
                print(f"  running G={G} T={T} ...", flush=True)
                cell = run_cell(G, T)
                all_cells.append(cell)
                print(f"    -> power={cell['power']:.3f}  ({cell['seconds']} s)")
                partial_path.write_text(json.dumps({"cells": all_cells}, indent=1))

    # Build outputs
    table = {G: {} for G in G_GRID}
    for c in all_cells:
        table[c["G"]][c["T"]] = c["power"]

    min_G_T10 = next((G for G in G_GRID if table[G].get(10, 0) >= 0.80), None)
    min_G_T13 = next((G for G in G_GRID if table[G].get(13, 0) >= 0.80), None)
    rec = (
        f"Minimum {min_G_T10} clusters × 10 blocks for 80% power"
        if min_G_T10 else (
            f"Minimum {min_G_T13} clusters × 13 blocks for 80% power"
            if min_G_T13 else "No cell reached 80% power on this grid"
        )
    )

    out = {
        "prereg": "research/PREREG-P4.md",
        "beta_true": BETA_TRUE,
        "z_crit": Z_CRIT,
        "reps": REPS,
        "grid": {"G": G_GRID, "T": T_GRID},
        "cells": all_cells,
        "power_table": {str(G): table[G] for G in G_GRID},
        "min_G_T10": min_G_T10,
        "min_G_T13": min_G_T13,
        "recommendation": rec,
    }
    (RESULTS_DIR / "p4_results.json").write_text(json.dumps(out, indent=1))

    csv_path = RESULTS_DIR / "power_table.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["G_clusters", "T_blocks", "power", "reps"])
        for c in all_cells:
            w.writerow([c["G"], c["T"], c["power"], c["reps"]])

    print("\nPower table:")
    print("G\\T  " + "  ".join(f"T={T:2d}" for T in T_GRID))
    for G in G_GRID:
        print(f"G={G:2d}  " + "  ".join(f"{table[G].get(T, 0):.3f}" for T in T_GRID))
    print(f"\n{rec}")

    if partial_path.exists():
        partial_path.unlink()


if __name__ == "__main__":
    main()
