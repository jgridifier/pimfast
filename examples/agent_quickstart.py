"""Quickstart example — runs in CI on SYNTHETIC data only."""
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
