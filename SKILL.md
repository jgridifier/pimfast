# SKILL.md — pimfast

## When to use

Use pimfast when you have a **panel dataset with blocks (e.g. time periods) and
clusters (e.g. entities)** and you want to estimate whether a covariate X makes
it more probable that one observation's outcome Y is larger than another's within
the same block. The probabilistic index PI(Y_i > Y_j | X_i > X_j) gives a
model-free, rank-based effect size that is robust to outliers and ties.

Typical setting: n ≥ 100, at least 10 blocks, at least 20 clusters.

Do NOT use pimfast when:
- You have fewer than 10 clusters — the jackknife SE is unreliable.
- You care about conditional means, not ranks — use OLS.
- Separation is detected (all fitted probabilities near 0 or 1).

---

## The call

```python
import numpy as np
import pimfast

rng = np.random.default_rng(42)
n, n_blocks, n_clusters = 200, 10, 20
block = np.repeat(np.arange(n_blocks), n // n_blocks)
cluster = np.tile(np.arange(n_clusters), -(-n // n_clusters))[:n]
X = rng.standard_normal(n)
Y = 0.4 * X + rng.standard_normal(n)

result = pimfast.fit(X, Y, block, cluster=cluster)
```

---

## How to judge the output

Always call `diagnostics()` and check the verdict before trusting a p-value:

```python
diag = result.diagnostics()
print(diag)                    # readable summary
if diag.verdict == "fail":
    raise RuntimeError("Diagnostics failed — do not trust the result.")
```

Key thresholds:

| Check | Warn | Fail |
|---|---|---|
| Convergence | — | max gradient ≥ 1e-6 |
| Separation | > 5% probs near 0/1 | > 20% |
| Ties | > 30% of pairs tied | — |
| Pairs per block | < 10 | < 3 |
| Clusters | < 20 | < 10 |
| SE ratio (cluster/sandwich) | > 1.3 | — |

Then run a permutation test:

```python
nt = result.null_test(kind="within_block", nperm=10000, seed=0)
print(nt.pvalue, nt.verdict)
```

A `'fail'` verdict means p ≤ 0.01 — strong evidence the null beta = 0 is wrong.
A `'warn'` verdict means p ∈ (0.01, 0.05] — marginal.

See `docs/HOW_TO_JUDGE.md` for the full judging guide including power table.

---

## When NOT to use

- Fewer than 10 clusters — jackknife SE will be unreliable.
- Y is binary and the null is about proportions — use a logistic regression.
- You need a conditional mean effect — the PIM estimates a rank probability.
- Diagnostics show separation or non-convergence.

**Do not promote to analysis-skills without Jared's dated approval in
`methods/pim/APPROVAL.md`.**
