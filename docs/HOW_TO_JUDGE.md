# HOW_TO_JUDGE.md — judging pimfast output

This guide is for analytical coding agents. After calling `pimfast.fit()`, always
run `diagnostics()` before trusting a p-value.

## Quick recipe

```python
result = pimfast.fit(X, Y, block, cluster=cluster)
diag = result.diagnostics()
if diag.verdict == "fail":
    raise RuntimeError(f"Diagnostics failed: {diag}")
nt = result.null_test(kind="within_block", nperm=10000, seed=0)
print(f"p = {nt.pvalue:.4f}  verdict = {nt.verdict}")
```

## Checks in `diagnostics()`

Thresholds marked HEURISTIC are not derived from a study; they are rules of thumb.

| Check | pass | warn | fail |
|---|---|---|---|
| `convergence` | max gradient < 1e-8 | 1e-8 ≤ max gradient < 1e-6 (HEURISTIC) | ≥ 1e-6 or not converged |
| `separation` | ≤ 5% probs near 0/1 | > 5% | > 20% |
| `tie_share` | ≤ 30% pairs tied | > 30% (HEURISTIC) | > 60% (HEURISTIC) |
| `min_pairs_per_block` | ≥ 10 | < 10 | < 3 |
| `n_clusters` | ≥ 80 (P4 power study) | 10–79 (below 80 needed for 80% power at PI 0.60) | < 10 |
| `se_ratio` | cluster/sandwich ≤ 1.3 | > 1.3 (HEURISTIC) | > 2.0 (HEURISTIC) |

## What good output looks like

```
DiagReport  verdict=pass
  [pass] convergence: 2.3e-14  (threshold=1e-08)  — Newton converged.
  [pass] separation: 0.000  (threshold=0.05)  — No separation detected.
  [pass] tie_share: 0.000  (threshold=0.30)  — Tie share 0.0%.
  [pass] min_pairs_per_block: 55  (threshold=10.0)  — Minimum pairs per block = 55.
  [pass] n_clusters: 100  (threshold=80.0)  — 100 clusters.
  [pass] se_ratio: 1.18  (threshold=1.3)  — max(cluster_se / sandwich_se) = 1.18.
```

## Which null to read

Use `null_test(kind='within_block')` as the primary test: it asks whether the
observed β could arise from random within-block permutation of outcomes.

Use `kind='cluster'` as a robustness check when you suspect cluster-level
confounding. It is more conservative and slower (no Numba path).

Verdict mapping:
- **pass** (p > 0.05): consistent with the null.
- **warn** (0.01 < p ≤ 0.05): marginal evidence against the null.
- **fail** (p ≤ 0.01): strong evidence against the null (H₀: β[0] = 0).

## Failure modes

**Separation**: all fitted probabilities near 0 or 1. The covariate perfectly
predicts the rank. The model is not identified; β is unreliable.

**Sandwich anti-conservatism**: if `se_ratio > 1.3`, cluster effects dominate.
The sandwich SE gives only 72% coverage in this regime; use `firm_jack` (default).

**Too few clusters**: below 10, the jackknife SE is unreliable. Between 10 and 79,
power is likely below 80% at PI = 0.60 (P4 study). The power table below shows
the minimum for 80% power.

**High tie share**: > 30% ties reduces the effective sample size; warn is raised.
Above 60% (HEURISTIC), fail is raised.

## When NOT to use it

- Fewer than 10 clusters — jackknife SE unreliable.
- Fewer than 80 clusters — power below 80% at PI = 0.60 (P4 study); proceed with caution.
- Separation detected.
- You need a conditional mean, not a rank probability — use OLS.
- Very few pairs per block (< 3).

## Minimum data size (P4 power study)

Pre-registered in `research/PREREG-P4.md` (committed before the run).
Synthetic panels; Wald test at α = 0.05 (two-sided), SE from `firm_jack`,
true PI = 0.60 (β ≈ 0.405), 500 reps per cell.

| G (clusters) | T = 5 blocks | T = 10 blocks | T = 13 blocks |
|---|---|---|---|
| 10 | 0.142 | 0.190 | 0.278 |
| 20 | 0.262 | 0.414 | 0.390 |
| 40 | 0.586 | 0.718 | 0.756 |
| 80 | 0.872 | **0.952** | **0.968** |

Full results: `research/results/power_table.csv`.

**Minimum recommended**: G = 80 clusters × T = 10 blocks for 80% power
(power = 0.952). No cell with G < 80 reaches 80% power on this grid.
Cells at G = 80 × T = 5 also pass (power = 0.872).
Full results in `research/results/p4_power.json`.

## Independent-seed reference check

To guard against accidental RNG drift, the null test was run on the same panel
(panel_seed = 20261129, nperm = 10000) under two independent seeds:

| kind | seed=0 (library) | seed=20261201 (independent) | \|diff\| | tol | passed |
|---|---|---|---|---|---|
| `within_block` | 0.7940 | 0.7924 | 0.0016 | 0.01 | ✓ |
| `cluster` | 0.7954 | 0.7965 | 0.0011 | 0.01 | ✓ |

Both differences are below the ±0.01 Monte Carlo tolerance.
Full results in `research/pim_null_ref_indep.json` (commit 867d87a).
