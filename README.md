# pimfast

**Fast probabilistic index models with cluster-robust inference.**

[![CI](https://github.com/jgridifier/pimfast/actions/workflows/ci.yml/badge.svg)](https://github.com/jgridifier/pimfast/actions/workflows/ci.yml)

pimfast fits logit and probit probabilistic index models (PIMs) on pair blocks with cluster-robust standard errors — cluster jackknife by default, plain sandwich as an option. At 10,000 within-block permutations of a 360-row panel it finishes in under half a second, versus roughly 75 seconds in the reference implementation.

**Pages site:** https://jgridifier.github.io/pimfast/

## Install

Source install only (not on a package index yet):

```
git clone https://github.com/jgridifier/pimfast.git
cd pimfast
pip install -e ".[test]"
```

## Quickstart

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
print(result.summary())
print(result.diagnostics())
```

## Judging output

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
diag = result.diagnostics()
print(diag.verdict)   # 'pass', 'warn', or 'fail'
print(diag)           # human-readable table
```

## Permutation null test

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
nt = result.null_test(kind="within_block", nperm=200, seed=0)
print(f"p = {nt.pvalue:.3f}  verdict = {nt.verdict}")
```

## Citations

Please cite the original papers:

- Thas O, De Neve J, Clement L & Ottoy J-P (2012). Probabilistic index models. *Journal of the Royal Statistical Society: Series B*, 74(4):623–671. doi:10.1111/j.1467-9868.2011.01020.x
- De Neve J & Thas O (2015). A regression framework for rank tests based on the probabilistic index model. *Journal of the Royal Statistical Society: Series C*, 64(2):253–273. doi:10.1111/rssc.12070
- Aronow PM, Samii C & Assenova VA (2015). Cluster-robust variance estimation for dyadic data. *Political Analysis*, 23(4):564–577. doi:10.1093/pan/mpv018

## License

MIT. See [NOTICE](NOTICE) for provenance.
