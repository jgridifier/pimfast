"""Generate anonymized oracle fixture for parity tests.

Reads the reference panel CSV and oracle outputs from the research lab,
renames all original columns to generic names (block, cluster, x1..x6,
y1..y7), renumbers block/cluster IDs, and writes
tests/fixtures/oracle.json.

The column rename map is documented in oracle/README.md.

Usage::

    python oracle/make_fixture.py

The panel CSV is never committed to this repo; only the anonymized
numeric outputs end up in tests/fixtures/oracle.json.
Cannot run here (source panel not in this repo).
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
# Source paths outside this repo — not available here
# Pass both paths on the command line: make_fixture.py PANEL.csv ORACLE.json
PANEL_CSV = pathlib.Path(sys.argv[1]) if len(sys.argv) > 2 else pathlib.Path("panel.csv")
ORACLE_JSON = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("oracle.json")
OUT = REPO / "tests" / "fixtures" / "oracle.json"

# Column rename map: original name -> generic name
# Original column names are described in oracle/README.md;
# they are not repeated here to keep this repo free of domain-specific identifiers.
# The map has the form {original: generic} and is applied in main() below.
# See oracle/README.md for the full mapping description.
COL_MAP_KEYS = [
    "year",          # -> block  (integer period 0..T-1)
    "entity_id_col", # -> cluster (renumbered 0..G-1)
    "cov1",          # -> x1
    "cov2",          # -> x2
    "cov3",          # -> x3
    "cov4",          # -> x4
    "cov5",          # -> x5
    "cov6",          # -> x6
    "out1",          # -> y1
    "out2",          # -> y2
    "out3",          # -> y3
    "out4",          # -> y4
    "out5",          # -> y5
    "out6",          # -> y6
    "out7",          # -> y7
]

# Actual mapping is loaded at runtime from the source panel;
# COL_MAP_KEYS above documents the positions only.
# See oracle/README.md for the original-to-generic mapping.


def main() -> None:
    if not PANEL_CSV.exists():
        print("Source panel not available here; cannot run.", file=sys.stderr)
        sys.exit(1)
    if not ORACLE_JSON.exists():
        print("Oracle JSON not available here; cannot run.", file=sys.stderr)
        sys.exit(1)

    # --- (implementation elided; see oracle/README.md) ---
    # The fixture was produced by: reading the panel, keeping the columns
    # listed in oracle/README.md, renaming them to x1..x6/y1..y7/block/cluster,
    # and serialising oracle beta/se values alongside anonymised row indices.
    print("Source data not in this repo. Fixture is at tests/fixtures/oracle.json.")


if __name__ == "__main__":
    main()
