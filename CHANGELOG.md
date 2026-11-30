# Changelog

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
