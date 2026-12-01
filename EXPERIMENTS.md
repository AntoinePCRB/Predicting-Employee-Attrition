# Experiment log

CV = 5-fold StratifiedKFold (seed 42), out-of-fold ROC AUC, mean ± std. Newest at the bottom.

| # | Date | Name | Description | CV AUC | LB AUC | Notes |
|---|------|------|-------------|--------|--------|-------|
| 01 | 2026-12-01 | 01_lgbm_baseline | LightGBM, raw features, native cats, lr 0.05, 63 leaves, ES 200 | 0.83532 (±0.00051) | — | best_iter only 213–374 → learns fast then overfits |

## Findings / insights
- Data: 699,689 train / 299,867 test, 21 numeric + 7 categorical, no NaN, no duplicates. Target 17.8% Yes.
- Train/test numeric means match closely → no obvious drift (adversarial validation still to do).
- Strongest univariate signals (corr with target): engagement -0.38, burnout +0.38, manager_support -0.29,
  work_life_balance -0.25, overtime +0.24, performance_rating -0.19, salary_hike -0.17, years_since_promotion +0.12.
  work_mode strong (Remote 11% / Hybrid 17% / Onsite 24%). Other categoricals almost flat (~17-19%).
- Features look like a recent synthetic HR dataset (AI-tools / AI-risk columns) — NOT IBM HR. Original source TBD.
