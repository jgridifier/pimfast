# AGENTS.md — working on pimfast

This file is for coding agents (and humans) picking up the repo.

## Purpose

`pimfast` is a **clean-room Python implementation** of probabilistic index models
(PIMs), with a Numba kernel for fast within-block permutation inference and a
leave-one-cluster-out jackknife variance estimator as the default. The R package
**pim 2.0.4 is the oracle** for parity checks. No pim source code is in this tree.

Provenance: written by AI coding agents from the published papers and the pim
documentation; benchmarked against pim 2.0.4 run as a separate program;
an independent implementation. See `NOTICE`.

Live pages: https://jgridifier.github.io/pimfast/  
Repo: https://github.com/jgridifier/pimfast

The package is not on PyPI. Do not publish it, create a PyPI account, or add a
publish workflow unless the owner has provided an explicit go.

## Repo map

```
src/pimfast/     Installable package
  _pairs.py      within_pairs(): within-block index pairs
  _core.py       fit(), pseudo(), vcov_sandwich(), vcov_firm()
  _vcov.py       vcov_jack(): leave-one-cluster-out jackknife
  _numba.py      perm_fit_numba(): Numba parallel permutation backend
  _fit.py        PimFit class and top-level fit() function
  _diag.py       Check, DiagReport, NullTestResult, diagnostics(), null_test()
tests/           Pytest suite (parity, vcov, diagnostics, null test, quickstart)
  fixtures/      oracle.json — anonymised numeric fixture (oracle from pim 2.0.4)
oracle/          Notes on how oracle outputs were produced
bench/           Speed comparison vs the reference implementation
research/        Pre-registrations and power-study results
  PREREG-P4.md   P4 power study pre-registration (frozen; committed before run)
  results/       Power table and raw results
docs/            GitHub Pages site (served from main, /docs) + API and judging docs
examples/        agent_quickstart.py — ≤ 15 lines, runs in CI
```

## Setup, tests, and parity

Python 3.10+. From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

That is what CI runs. All 99+ tests pass.

Parity: 24 fits / 29 coefficients from pim 2.0.4, max |Δβ| ≤ 1e-8 (sandwich SE);
50 permutation refits, max |Δβ| ≤ 1e-10. See `tests/test_parity.py`.

## Invariants

1. **R is the oracle.** pim 2.0.4 (run as a black box) is the source of truth for
   parity. Do not adjust tolerances to hide disagreements.
2. **Anonymised fixture.** `tests/fixtures/oracle.json` contains only numeric data
   with renamed columns (x1..x6, y1..y7, block, cluster). No entity names or domain
   words. See `oracle/README.md`.
3. **Default vcov is `firm_jack`.** The jackknife variance estimator is the default
   because it passes coverage (94.2% / 94.1%) while `sandwich` fails (72%) and
   the other options also miss. Do not change the default without a new coverage study.
4. **Synthetic data only.** No real entity names or private data in the repo.
   Examples use `np.random.default_rng`.
5. **Numba for permutations, NumPy for everything else.** No Rust; Numba was chosen
   by benchmark (0.60 s vs 75 s in R at 10,000 perms). Do not add a Rust core.
6. **No neural nets.** This is a classical nonparametric method.
7. **`research/` is frozen after the run.** Do not edit a pre-registration's
   hypotheses, seeds, or margins after its run.
8. **No publishing.** Do not create a release tag, PyPI project, or crates.io entry.

## Common tasks

```bash
# full test suite
pytest -q

# single test file
pytest -q tests/test_parity.py

# bench (writes bench/results.json; needs 4 vCPU for fair comparison)
taskset -c 0-3 nice -n 10 python bench/run.py

# power study (pre-registered; run once only)
taskset -c 0-3 nice -n 10 python research/power_study.py

# build sdist + wheel
python -m build

# twine check
twine check dist/*
```

## Where the site lives

GitHub Pages is served from `main`, folder `/docs`.
Run `python fill.py --config site.json --out docs --force` from the repo root
after editing `site.json` to regenerate the HTML pages.

| File | Role |
|---|---|
| `docs/index.html` | Overview |
| `docs/how-it-works.html` | Method and math |
| `docs/quickstart.html` | Install and first run |
| `docs/example.html` | Worked example |
| `docs/judging.html` | How to judge the output |
| `docs/benchmarks.html` | Speed and parity |
| `docs/api.html` | API reference |
| `docs/provenance.html` | Provenance |
| `docs/cite.html` | Citation and changelog |
| `docs/api.md` | API reference (Markdown) |
| `docs/HOW_TO_JUDGE.md` | Judging guide for agents |
| `docs/assets/` | CSS, JS, logo, favicons |
