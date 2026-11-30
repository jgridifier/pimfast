"""Generate the PNG figures used on the Pages site (docs/assets/). SYNTHETIC data only.

Run:  python examples/plot_site.py
The power curve reads research/results/p4_results.json (pre-registered P4 study).
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pimfast

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"

rng = np.random.default_rng(2026)           # same panel as docs/example.html
n, G, T = 300, 30, 10
block = np.repeat(np.arange(T), n // T)
cluster = rng.integers(0, G, n)
X = rng.standard_normal(n)
Y = 0.5 * X + rng.normal(0, 1, n)
res = pimfast.fit(X, Y, block, cluster=cluster)
nt = res.null_test(kind="within_block", nperm=10000, seed=0)
b, se = float(res.beta[0]), float(res.se[0])
print(f"beta={b:.4f} se={se:.4f} p={nt.pvalue:.4f} verdict={nt.verdict} PI(Z=1)={1/(1+np.exp(-b)):.4f}")

pi_, pj_ = res.pairs[:, 0], res.pairs[:, 1]
Z = X[pj_] - X[pi_]
W = (Y[pi_] < Y[pj_]).astype(float) + 0.5 * (Y[pi_] == Y[pj_])
edges = np.linspace(-3, 3, 13)
mid = 0.5 * (edges[1:] + edges[:-1])
emp = [W[(Z >= lo) & (Z < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
zz = np.linspace(-3, 3, 200)
expit = lambda t: 1 / (1 + np.exp(-t))

fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
ax.fill_between(zz, expit((b - 1.96 * se) * zz), expit((b + 1.96 * se) * zz), color="#aecbfa", alpha=.6, label="95% band (firm_jack SE)")
ax.plot(zz, expit(b * zz), color="#1a73e8", lw=2, label="fitted PI(Z)")
ax.plot(mid, emp, "o", color="#202124", ms=4, label="binned pair proportion")
ax.axhline(.5, color="#9aa0a6", lw=1, ls="--")
ax.set_xlabel("covariate difference Z = X_j - X_i (same block)"); ax.set_ylabel("P(Y_i < Y_j)")
ax.legend(frameon=False, fontsize=8); ax.set_title("Fitted probabilistic index curve (synthetic, 300 obs)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "example-fit.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.2), dpi=130)
ax.hist(nt.perm_betas, bins=40, color="#9aa0a6")
ax.axvline(nt.beta_obs, color="#d93025", lw=2, label=f"observed beta = {nt.beta_obs:.3f}")
ax.set_xlabel("beta under 10,000 within-block permutations of Y"); ax.set_ylabel("count")
ax.legend(frameon=False); ax.set_title("Observed statistic against the permutation null", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "example-null.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.2), dpi=130)
for t in range(4):
    m = block == t
    ax.scatter(X[m], Y[m] + 4 * t, s=10, label=f"block {t}")
    ax.axhline(4 * t, color="#e8eaed", lw=.8)
ax.set_xlabel("X"); ax.set_ylabel("Y (blocks offset vertically)")
ax.set_title("Pairs are formed only inside a block (4 of 10 blocks shown)", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=7, ncol=4); fig.tight_layout(); fig.savefig(OUT / "concept.png"); plt.close(fig)

pj = ROOT / "research" / "results" / "p4_results.json"
if pj.exists():
    d = json.loads(pj.read_text())
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
    Gs = d["grid"]["G"]
    for Tb in d["grid"]["T"]:
        ax.plot(Gs, [d["power_table"][str(g)][str(Tb)] for g in Gs], marker="o", label=f"{Tb} blocks")
    ax.axhline(.8, color="#5f6368", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_xticks(Gs); ax.set_xticklabels(Gs)
    ax.set_xlabel("clusters G"); ax.set_ylabel("power (Wald, firm_jack SE)")
    ax.set_title("P4: power at PI = 0.60, 500 reps per cell", loc="left", fontsize=11)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "power-curve.png"); plt.close(fig)
