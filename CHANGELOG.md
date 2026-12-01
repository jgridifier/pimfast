# Changelog

## 0.1.1 — 2026-12-01

P4 power study complete (all 12 cells).

- P4 power study final results: all 12 cells done (4 × G × 3 × T, 500 reps each).
  No cell with G < 80 reaches 80% power. Minimum: G = 80 × T = 10 blocks
  (power = 0.952) at PI = 0.60. Full table in `research/results/p4_power.json`.
- Null-test reference check: within-block p = 0.7940, cluster p = 0.7954
  (panel seed = 20261129, nperm = 10000, seed = 0); both |diff| = 0.0 < 0.01.
  Results in `research/results/null_ref_check.json`.
- Updated `docs/HOW_TO_JUDGE.md` and `docs/judging.html` with the complete power
  table and minimum recommendation.
- Added `test_null_ref_check_within_block` and `test_null_ref_check_cluster`.

## 0.1.0 — 2026-11-29

Initial release.

- Logit and probit probabilistic index models on within-block pairs.
- Batched Newton–Raphson solver (NumPy) and parallel per-permutation Numba backend.
- Variance estimators: `firm_jack` (default, leave-one-cluster-out jackknife),
  `firm` (dyadic cluster-robust with G/(G−1) factor), `sandwich` (pim default,
  for parity only).
- `PimFit.diagnostics()`: six checks (convergence, separation, ties, pairs per
  block, cluster count, SE ratio) with pass/warn/fail verdicts.
- `PimFit.null_test()`: within-block and cluster permutation tests.
- Parity: 24 fits / 29 coefficients vs pim 2.0.4, max |Δβ| ≤ 1e-8 (sandwich SE);
  50 permutation refits, max |Δβ| ≤ 1e-10.
- P4 power study: minimum clusters × blocks for 80% power at PI = 0.60.
- Pages site at https://jgridifier.github.io/pimfast/.
