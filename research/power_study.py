"""P4 power study: minimum clusters × blocks for 80% power at PI = 0.60.

Pre-registered in research/PREREG-P4.md (committed f07ec1d before this run).

Usage::

    taskset -c 0-3 nice -n 10 python research/power_study.py

Results are written to research/results/p4_results.json and
research/results/power_table.csv.
"""
from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from pimfast._core import fit as _fit_core
from pimfast._pairs import within_pairs
from pimfast._vcov import vcov_jack

# Pre-registered parameters (PREREG-P4.md)
BETA_TRUE = math.log(0.6 / 0.4)   # ≈ 0.405
G_GRID = [10, 20, 40, 80]
T_GRID = [5, 10, 13]
REPS = 500
Z_CRIT = 1.96
MASTER_SEED = 20261129
RESULTS_DIR = HERE / "results"


def panel(rng: np.random.Generator, beta: float, nf: int, nt: int):
    """DGP from p3_sim.py (ported unchanged).

    nf clusters, nt blocks; cluster effects c_g ~ N(0, sqrt(0.6));
    outcome effects a_g ~ N(0, 1); each block draws k entities from
    round(Uniform(18, 36) × nf / 40).
    """
    c = rng.normal(0, math.sqrt(0.6), nf)
    a = rng.normal(0, 1, nf)
    firm_list, block_list, x_list = [], [], []
    for t in range(nt):
        k = int(round(rng.integers(18, 36) * nf / 40))
        k = max(k, 2)   # need at least 2 for a pair
        s = np.sort(rng.choice(nf, k, replace=False))
        firm_list.extend(s.tolist())
        block_list.extend([t] * k)
        x_list.extend((c[s] + rng.normal(0, math.sqrt(0.4), k)).tolist())
    firm = np.array(firm_list, dtype=np.int64)
    block = np.array(block_list, dtype=np.int64)
    x = np.array(x_list, dtype=np.float64)
    y = beta * x + a[firm] + rng.normal(0, 1, len(x))
    return firm, block, x, y


def one_rep(args: tuple) -> dict:
    """Run a single (G, T, rep) cell."""
    G, T, r = args
    rng = np.random.default_rng([MASTER_SEED, G, T, r])
    firm, block, x, y = panel(rng, BETA_TRUE, G, T)
    pairs = within_pairs(block)
    if len(pairs) == 0:
        return {"G": G, "T": T, "r": r, "rejected": False, "error": "no_pairs"}
    try:
        f = _fit_core(x, y, pairs)
        se2 = vcov_jack(x, y, block, firm)[0, 0]
        if se2 <= 0:
            return {"G": G, "T": T, "r": r, "rejected": False, "error": "non_pos_var"}
        z = f["beta"][0] / math.sqrt(se2)
        return {"G": G, "T": T, "r": r, "rejected": bool(abs(z) > Z_CRIT), "z": z}
    except Exception as exc:
        return {"G": G, "T": T, "r": r, "rejected": False, "error": str(exc)[:80]}


def run_cell(G: int, T: int) -> dict:
    """Run all reps for one (G, T) cell using Pool(4)."""
    args = [(G, T, r) for r in range(REPS)]
    with Pool(4) as pool:
        results = pool.map(one_rep, args, chunksize=25)
    n_ok = sum(1 for r in results if "error" not in r)
    n_rejected = sum(1 for r in results if r.get("rejected", False))
    power = n_rejected / REPS
    return {
        "G": G,
        "T": T,
        "reps": REPS,
        "n_ok": n_ok,
        "n_rejected": n_rejected,
        "power": round(power, 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = RESULTS_DIR / "p4_partial.json"

    # Load partial results if interrupted
    cells_done: dict = {}
    if partial_path.exists():
        try:
            cells_done = {
                (c["G"], c["T"]): c
                for c in json.loads(partial_path.read_text()).get("cells", [])
            }
            print(f"Resuming from {len(cells_done)} completed cells.")
        except Exception:
            cells_done = {}

    t_start = time.time()
    all_cells = []

    for G in G_GRID:
        for T in T_GRID:
            if (G, T) in cells_done:
                all_cells.append(cells_done[(G, T)])
                print(f"  skip G={G} T={T} (cached power={cells_done[(G,T)]['power']:.3f})")
                continue
            print(f"  running G={G} T={T} ...", flush=True)
            t0 = time.time()
            cell = run_cell(G, T)
            cell["seconds"] = round(time.time() - t0, 1)
            all_cells.append(cell)
            print(f"    power={cell['power']:.3f}  ({cell['seconds']} s)", flush=True)
            # save partial
            partial_path.write_text(json.dumps({"cells": all_cells}, indent=1))

    total_seconds = round(time.time() - t_start, 1)

    # Build power table
    table: dict[int, dict[int, float]] = {G: {} for G in G_GRID}
    for cell in all_cells:
        table[cell["G"]][cell["T"]] = cell["power"]

    # Find minimum recommended cells (G at T=10 or T=13 for 80% power)
    min_G_T10 = next((G for G in G_GRID if table[G].get(10, 0) >= 0.80), None)
    min_G_T13 = next((G for G in G_GRID if table[G].get(13, 0) >= 0.80), None)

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
        "recommendation": (
            f"Minimum {min_G_T10} clusters at T=10 blocks for 80% power"
            if min_G_T10
            else (
                f"Minimum {min_G_T13} clusters at T=13 blocks for 80% power"
                if min_G_T13
                else "No cell reached 80% power on this grid"
            )
        ),
        "total_seconds": total_seconds,
    }

    out_path = RESULTS_DIR / "p4_results.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"\nResults written to {out_path}")

    # CSV table
    csv_path = RESULTS_DIR / "power_table.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["G_clusters", "T_blocks", "power", "reps"])
        for cell in all_cells:
            writer.writerow([cell["G"], cell["T"], cell["power"], cell["reps"]])
    print(f"CSV written to {csv_path}")

    print("\nPower table:")
    header = "G\\T  " + "  ".join(f"T={T:2d}" for T in T_GRID)
    print(header)
    for G in G_GRID:
        row = f"G={G:2d}  " + "  ".join(f"{table[G].get(T, 0):.3f}" for T in T_GRID)
        print(row)
    print(f"\n{out['recommendation']}")
    print(f"Total time: {total_seconds} s")

    # Clean up partial
    if partial_path.exists():
        partial_path.unlink()


if __name__ == "__main__":
    main()
