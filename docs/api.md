# API reference

## `pimfast.fit`

```python
pimfast.fit(
    X,
    Y,
    block,
    *,
    cluster=None,
    link="logit",
    vcov="firm_jack",
) -> PimFit
```

Fit a probabilistic index model (PIM) on within-block pairs.

**Parameters**

| Name | Type | Description |
|---|---|---|
| `X` | array-like (n,) or (n, k) | Covariate matrix. |
| `Y` | array-like (n,) | Outcome vector. |
| `block` | array-like (n,) | Block indicator (e.g. time period). Pairs are formed within blocks. |
| `cluster` | array-like (n,), optional | Cluster indicator (e.g. entity). Required for `vcov='firm_jack'` and `vcov='firm'`. |
| `link` | `'logit'` \| `'probit'` | Link function. Default `'logit'`. Numba backend only supports `'logit'`; `'probit'` falls back to NumPy. |
| `vcov` | `'firm_jack'` \| `'firm'` \| `'sandwich'` | Variance estimator. Default `'firm_jack'` (leave-one-cluster-out jackknife). |

**Returns** `PimFit`

---

## `pimfast.PimFit`

Result object returned by `fit()`.

### Attributes

| Name | Type | Description |
|---|---|---|
| `beta` | ndarray (k,) | Coefficient estimates. |
| `se` | ndarray (k,) | Standard errors from `vcov`. |
| `vcov_mat` | ndarray (k, k) | Covariance matrix. |
| `pairs` | ndarray (npairs, 2) | Within-block index pairs. |
| `link` | str | Link function used. |
| `vcov` | str | Variance estimator used. |
| `n` | int | Number of observations. |
| `n_pairs` | int | Number of within-block pairs. |
| `n_blocks` | int | Number of unique blocks. |
| `n_clusters` | int or None | Number of unique clusters. |
| `converged` | bool | Whether Newton–Raphson converged. |

### Methods

#### `diagnostics() -> DiagReport`

Run all diagnostic checks. See [`DiagReport`](#diagreport).

#### `null_test(kind='within_block', nperm=10000, seed=0) -> NullTestResult`

Permutation null test for `beta[0] == 0`.

- `kind='within_block'`: permute Y within each block (uses Numba for logit).
- `kind='cluster'`: permute Y within each cluster across blocks.

#### `summary() -> str`

Readable one-table summary of coefficients, SEs, and z-statistics.

---

## `pimfast.DiagReport`

Collection of diagnostic checks.

### Attributes

| Name | Type | Description |
|---|---|---|
| `checks` | list[Check] | Individual check results. |
| `verdict` | str | Worst verdict across checks. |

### Methods

| Method | Returns | Description |
|---|---|---|
| `to_dict()` | dict | Serialise to a plain dict. |
| `__str__()` | str | Readable multi-line summary. |

---

## `pimfast.Check`

Frozen dataclass for a single diagnostic check.

| Field | Type | Description |
|---|---|---|
| `name` | str | Machine-readable name. |
| `verdict` | `'pass'` \| `'warn'` \| `'fail'` | Outcome. |
| `value` | float | Measured value. |
| `threshold` | float or None | Reference threshold. |
| `reason` | str | Human-readable explanation. |

---

## `pimfast.NullTestResult`

| Field | Type | Description |
|---|---|---|
| `kind` | str | `'within_block'` or `'cluster'`. |
| `pvalue` | float | Two-sided p-value for `beta[0] == 0`. |
| `nperm` | int | Number of permutations. |
| `verdict` | `'pass'` \| `'warn'` \| `'fail'` | `'fail'` = strong evidence (p ≤ 0.01). |
| `reason` | str | Human-readable explanation. |
| `beta_obs` | float | Observed first coefficient. |
| `perm_betas` | ndarray (nperm,) | Permuted first-coefficient values. |

---

## Low-level functions

```python
pimfast.within_pairs(block)        # (n,) -> (npairs, 2) pair indices
pimfast.pseudo(Y, pairs)           # pseudo-observations
pimfast.vcov_sandwich(f, pairs)    # sandwich variance matrix
pimfast.vcov_firm(f, pairs, cluster, small=True)  # dyadic cluster-robust
pimfast.vcov_jack(X, Y, block, cluster)           # leave-one-cluster-out jackknife
```
