"""pim step 4 owed check (2026-12-01): library default null_test p (nperm=10000, seed=0) vs a 10,000-draw
reference with an INDEPENDENT seed (20261201), same fixed SYNTHETIC panel as pimfast research/null_ref_check.py
(panel seed 20261129). Pre-stated: pass if |diff| <= 0.01 for both kinds; run once, no re-run."""
import json, time, numpy as np, sys
sys.path.insert(0, '/workspace/methods-scout/2026-12-01/libs/pimfast/src'); import pimfast
rng = np.random.default_rng(20261129)
n_blocks, n_per_block, n_clusters = 10, 20, 10; n = n_blocks * n_per_block
block = np.repeat(np.arange(n_blocks), n_per_block)
cluster = np.tile(np.arange(n_clusters), -(-n // n_clusters))[:n]
X = rng.standard_normal(n); Y = rng.standard_normal(n)
pf = pimfast.fit(X, Y, block, cluster=cluster)
rec = []
for kind in ('within_block', 'cluster'):
    a = pf.null_test(kind=kind, nperm=10000, seed=0).pvalue
    b = pf.null_test(kind=kind, nperm=10000, seed=20261201).pvalue
    mcse = float(np.sqrt(2 * b * (1 - b) / 10000))
    rec.append(dict(kind=kind, p_library_seed0=a, p_reference_seed20261201=b, diff=abs(a - b), mc_se_of_diff=mcse, tol=0.01, passed=abs(a - b) <= 0.01))
out = dict(pimfast_commit='867d87a', panel_seed=20261129, results=rec)
json.dump(out, open('pim_null_ref_indep.json', 'w'), indent=1); print(json.dumps(out, indent=1))
