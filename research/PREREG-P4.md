# Pre-registration P4: Power study for minimum-cells recommendation

**Date:** 2026-11-29  
**Author:** jgridifier (AI coding agent)  
**Version:** 1.0 (frozen before any run)

---

## 1. Goal

Determine the minimum combination of clusters × blocks needed for 80% power when
the true probabilistic index (PI) is 0.60, i.e. β_logit ≈ log(0.6/0.4) ≈ 0.405.
This number will update the `n_clusters` warn threshold in `diagnostics()` and the
recommendation in `docs/HOW_TO_JUDGE.md`.

## 2. Hypotheses

H1: There exists a minimum (G, T) pair such that power ≥ 0.80 for the Wald test
of β[0] = 0 at level α = 0.05 (two-sided, z-critical = 1.96), when β_true ≈ 0.405.

## 3. Data-generating process

Function `panel(rng, beta, nf=G, nt=T)` from `research/power_study.py`
(ported from `p3_sim.py`):

- G clusters; cluster effects c_g ~ N(0, √0.6)
- T blocks; observation effects a_g ~ N(0, 1)  
- Each block t: draw k_t ~ round(Uniform(18, 36) × G/40) entities at random
- X: covariate = c_g + N(0, √0.4)
- Y: outcome = β × X + a_g + N(0, 1)

## 4. Design

| Factor | Levels |
|---|---|
| G (clusters) | 10, 20, 40, 80 |
| T (blocks) | 5, 10, 13 |
| Reps per cell | 500 |
| β_true | 0.405 (PI ≈ 0.60) |
| Test | Wald: z = β̂[0] / SE_firm_jack; reject if \|z\| > 1.96 |
| SE estimator | `vcov='firm_jack'` |

Grid: 4 × 3 = 12 cells × 500 reps = 6,000 total fits.

## 5. Metric and pass/fail bars

- **Primary metric**: fraction of reps where |z| > 1.96 (empirical power)
- **Pass bar**: power ≥ 0.80 in a cell
- **Minimum recommended cell**: the smallest G at T = 10 (or T = 13 if T=10 never
  reaches 80%) that passes the bar
- **Report**: honest, including cells that miss the bar

## 6. Seeds

- Master seed: 20261129
- Cell (G, T, rep r) seed: `[20261129, G, T, r]`

## 7. Infrastructure

- Python `multiprocessing.Pool(4)`
- Prefix: `nice -n 10 python`
- Results: `research/results/p4_results.json` and `research/results/power_table.csv`

## 8. Protocol

1. Commit and push this pre-registration (BEFORE running).
2. Run `research/power_study.py` with 4 workers.
3. Record results honestly; do NOT re-run to chase the bar.
4. Update `docs/HOW_TO_JUDGE.md` and `_diag.py` threshold based on results.
