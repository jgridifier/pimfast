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

| Check | pass | warn | fail |
|---|---|---|---|
| `convergence` | max gradient < 1e-6 | — | ≥ 1e-6 |
| `separation` | ≤ 5% probs near 0/1 | > 5% | > 20% |
| `tie_share` | ≤ 30% pairs tied | > 30% | — |
| `min_pairs_per_block` | ≥ 10 | < 10 | < 3 |
| `n_clusters` | ≥ 20 | < 20 | < 10 |
| `se_ratio` | cluster/sandwich ≤ 1.3 | > 1.3 | — |

## What good output looks like

```
DiagReport  verdict=pass
  [pass] convergence: 2.3e-14  (threshold=1e-06)  — Newton converged.
  [pass] separation: 0.000  (threshold=0.05)  — No separation detected.
  [pass] tie_share: 0.000  (threshold=0.30)  — Tie share 0.0%.
  [pass] min_pairs_per_block: 55  (threshold=10.0)  — Minimum pairs per block = 55.
  [pass] n_clusters: 30  (threshold=20.0)  — 30 clusters.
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

**Too few clusters**: below 10, the jackknife SE is unreliable. Between 10 and 20,
it is noisy. The power table below shows the minimum for 80% power.

**High tie share**: > 30% ties reduces the effective sample size; warn is raised.

## When NOT to use it

- Fewer than 10 clusters — jackknife SE unreliable.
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
| 80 | 0.872 | (see results) | (see results) |

Full results: `research/results/power_table.csv`.

**Minimum recommended**: see `research/results/p4_results.json` for the minimum G
at T = 10 (or T = 13) that reaches 80% power. On the grid tested, G = 80 is the
first to pass at T = 5 (power = 0.872). Update this table after the full run.
