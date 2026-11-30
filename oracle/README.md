# oracle/

This folder describes how the parity fixture was produced.

## oracle.json (in tests/fixtures/)

`tests/fixtures/oracle.json` is an **anonymised numeric fixture** derived from
pim 2.0.4 (R package) oracle outputs that were recorded on 2026-11-17.

**R is NOT installed on this machine.** The oracle outputs were recorded
earlier in the research-lab run (`runs/2026-11-17/pim2/`), not by running R here.
See research-lab issue #63 (parity build step, `eng_parity.json`) for the
recorded numbers.

## What the fixture contains

The fixture stores:

- `panel`: anonymised numeric columns from the input panel
  (column rename map below; no entity names, no domain words)
- `fits`: 24 fits with renamed column references and oracle β/SE values
- `perm_rows`: row indices for the 50-permutation subset
- `perms`: 50 permuted Y vectors (numeric values only) and oracle β values

## Column rename map

| Original column | Fixture name |
|---|---|
| year (2013–2025) | block (0–12) |
| entity id | cluster (0 … G−1) |
| covariate 1 | x1 |
| covariate 2 | x2 |
| covariate 3 | x3 |
| covariate 4 | x4 |
| covariate 5 | x5 |
| covariate 6 | x6 |
| outcome 1 | y1 |
| outcome 2 | y2 |
| outcome 3 | y3 |
| outcome 4 | y4 |
| outcome 5 | y5 |
| outcome 6 | y6 |
| outcome 7 | y7 |

Fit labels have been replaced with `fit_01` … `fit_24`.

## Parity bars (from build plan step 1)

- 24 fits / 29 coefficients: max |Δβ| ≤ 1e-8 (sandwich SE)
- 50 permutation refits: max |Δβ| ≤ 1e-10

Actual values recorded: max |Δβ| = 3.3e-15, max |ΔSE| = 6.6e-15 (sandwich);
permutation refits max |Δβ| = 5.3e-16.

## make_fixture.py

`oracle/make_fixture.py` is the script that produced `tests/fixtures/oracle.json`
from the research-lab data. It is provided for reproducibility; it cannot be rerun
here because the source panel is not in this repo (it contains entity identifiers).
