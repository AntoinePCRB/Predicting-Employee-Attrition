# Experiment log

CV = 5-fold StratifiedKFold (seed 42), out-of-fold ROC AUC, mean ± std. Newest at the bottom.

| # | Date | Name | Description | CV AUC | LB AUC | Notes |
|---|------|------|-------------|--------|--------|-------|
| 01 | 2026-12-01 | 01_lgbm_baseline | LightGBM, raw features, native cats, lr 0.05, 63 leaves, ES 200 | 0.83532 (±0.00051) | 0.83684 | best_iter only 213–374 → learns fast then overfits |
| 02a | 2026-12-01 | 02a_lgbm_orig | = 01 + original 5k rows appended to train part of each fold | 0.83532 (±0.00052) | — | no gain (5k rows = <1% of training data) |
| 02b | 2026-12-01 | 02b_lgbm_orig_flag | = 02a + is_original flag | 0.83527 (±0.00056) | — | no gain |
| 03a | 2026-12-01 | 03a_ratios | = 01 + 5 ratios (income/level, promo stagnation, tenure share, years/company, overtime×commute) | 0.83535 (±0.00047) | — | +0.00003 = noise |
| 03b | 2026-12-01 | 03b_score_combos | = 01 + 5 score combos (engagement−burnout, etc.) | 0.83495 (±0.00047) | — | −0.00037 |
| 03c | 2026-12-01 | 03c_orig_rates | = 01 + 22 per-value attrition rates from original (smoothed, m=20) | 0.83519 (±0.00047) | — | −0.00013 |
| 03d | 2026-12-01 | 03d_num_as_cat | = 01 + 10 numerics (11–100 levels) as LightGBM native categorical | 0.83343 (±0.00065) | — | −0.0019, best_iter ~150 → native cat with ~90 levels overfits |
| 04-1 | 2026-12-01 | 04_xgb_depth1 | XGBoost CPU, raw feats, lr 0.1, max_depth=1 (purely additive) | 0.83561 (±0.00061) | — | best_iter 3–5k, 13.6 min |
| 04-2 | 2026-12-01 | 04_xgb_depth2 | = 04 with max_depth=2 (pairwise interactions) | **0.83609** (±0.00058) | — | BEST so far, best_iter ~1.3k, 5.9 min |
| 04-3 | 2026-12-01 | 04_xgb_depth3 | max_depth=3 | 0.83587 (±0.00053) | — | |
| 04-4 | 2026-12-01 | 04_xgb_depth4 | max_depth=4 | 0.83566 (±0.00059) | — | |
| 04-6 | 2026-12-01 | 04_xgb_depth6 | max_depth=6 | 0.83514 (±0.00058) | — | best_iter ~150 |
| 05-tune | 2026-12-01 | Optuna XGB shallow (60 trials, GPU, lr 0.1) | depth 2–4, mcw, subsample, colsample, L1/L2, gamma, max_bin. Best → params/05_xgb_best.json | 0.83637 (mean fold AUC) | — | trial #54; converged after ~#32 |
| 05 | 2026-12-01 | 05_xgb_tuned | XGB GPU, v1 best params (depth 2, colsample 0.33, lambda 84, max_bin 1024), lr 0.03, ES 500 | **0.83645** (±0.00062) | — | NEW BEST. best_iter 6–8k. Better than 04-2 on all 5 folds |
| 05b-tune | 2026-12-01 | Optuna v2 (30 trials, widened bounds, depth fixed 2) | colsample 0.08–0.5, lambda 10–2000, mcw 0.05–20, max_bin ≤4096 → params/05b_xgb_best.json | 0.83645 (mean fold, lr 0.1) | — | +0.00008 vs v1: plateau reached |
| 05b | 2026-12-01 | 05b_xgb_tuned | XGB GPU, v2 best (colsample 0.27, lambda 64, alpha 8, subsample 0.86, max_bin 1024), lr 0.03 | **0.83651** (±0.00058) | 0.83778 | NEW BEST. ≥ v1 on 5/5 folds (fold 3 tie). Rank-avg v1+v2 = 0.83651 (corr 0.9995 → no blend gain) |
| 06 | 2026-12-01 | 06_catboost_value_token | CatBoost GPU depth 6, lr 0.06, max_ctr_complexity 2; raw numerics + every numeric ALSO as categorical token | 0.83641 (±0.00052) | — | ~5 min/fold. Strong + different from XGB (corr 0.996) |
| 07 | 2026-12-01 | 07_glm_staircase_C* | Logistic regression on sparse one-hot of every exact value (min_freq 30) + integer-part one-hot + standardized raw numerics | C=0.01: 0.83571, 0.003: 0.83567, 0.03: 0.83556, 0.1: 0.83504, 0.001: 0.83538 | — | purely additive! beats XGB depth1 (0.83561). ~1 min/fold |
| 08 | 2026-12-01 | 08_xgb_glm_start_C0.01 | XGB 05b params, base_margin = staircase GLM (C=0.01) fitted on the training fold | 0.83641 (±0.00069) | — | good alone but adds NOTHING to the stack (stack already combines XGB + GLM) |
| 09 | 2026-12-01 | 09_realmlp_s42_e4 | RealMLP (pytabkit) GPU, 4 epochs, batch 512, n_ens 4, width 256×3; + integer-part tokens + income 3-digit chunk | 0.83529 (±0.00059) | — | 1 min/fold. Too weak: adds nothing to the stack. Community: 0.83616 |
| 09A | 2026-12-01 | 09_realmlp_..._epochs3_batch256_ens8_dec1 | + decimal-digit tokens, 3 epochs, batch 256, 8 nets | 0.83563 (±0.00054) | — | local, 1.4 min/fold |
| 09B | 2026-12-01 | 09_realmlp_..._epochs8_batch512_ens4_dec1 | 8 epochs (Kaggle GPU) | 0.83559 | — | more epochs = no gain |
| 09C | 2026-12-01 | 09_realmlp_..._custom0_val0 | RealMLP default architecture (no overrides) | 0.83575 (±0.00058) | — | +0.00012 vs our arch |
| 09D | 2026-12-01 | 09_realmlp_..._custom1_val1 | + every numeric (≤100 values) as exact-value categorical | **0.83588** (±0.00063) | — | best NN; stack weight ≈ 0 (Spearman 0.996 with XGB) |
| 10 | 2026-12-01 | 10_stack_3m | LR stacker (C=0.01) on standardized logits, nested CV (2nd split seed 2026), greedy forward selection: 05b + 06 + 07(C=0.1) | **0.83683** | **0.83821** | +0.00032 vs best single. Weights 0.62 / 0.65 / 0.35 |

## Findings / insights
- Data: 699,689 train / 299,867 test, 21 numeric + 7 categorical, no NaN, no duplicates. Target 17.8% Yes.
- Train/test numeric means match closely → no obvious drift (adversarial validation still to do).
- Strongest univariate signals (corr with target): engagement -0.38, burnout +0.38, manager_support -0.29,
  work_life_balance -0.25, overtime +0.24, performance_rating -0.19, salary_hike -0.17, years_since_promotion +0.12.
  work_mode strong (Remote 11% / Hybrid 17% / Onsite 24%). Other categoricals almost flat (~17-19%).
- Features look like a recent synthetic HR dataset (AI-tools / AI-risk columns) — NOT IBM HR. Original source TBD.
- Original dataset: data/original/employee_attrition_hr_2026.csv — 5,000 rows, same 27 features + attrition
  (+ employee_id, dropped), no NaN, 17.9% Yes, no exact row overlap with train. Synthetic data has smaller stds
  (~15% less) and STRONGER target correlations than the original. Appending it as rows: no gain (exp 02).
  Ideas left: use original as a feature source (per-value attrition rate from original, or a model trained on original).
- Exp 03 (feature groups, one at a time on LGBM baseline): NOTHING helped. Raw features already carry the signal the
  trees need; extra columns add noise/dilution. Native-categorical numerics clearly overfit (−0.0019).
  Hypothesis: target is a smooth, mostly additive function of the raw features → gains will come from
  regularisation/tuning and model diversity rather than hand-made features. To test: LGBM num_leaves=2 (additive model).
- Exp 04 (interaction-depth diagnostic, XGBoost): depth1 0.83561 > LGBM-63-leaves 0.83532 → target is mostly ADDITIVE.
  depth2 best (0.83609, better on all 5 folds than depth1) → a few pairwise interactions matter; depth ≥3 only adds noise.
  Strategy: shallow/regularised GBDTs (depth 2–3, LGBM num_leaves 3–4), GAM-like models (logistic regression on
  binned/spline features + selected pairwise interactions), then ensemble.
- Exp 05 Optuna (60 trials): best = depth 2, max_bin 1024, colsample 0.33, reg_lambda 84, subsample 0.67, mcw 1.3.
  Top-15 trials ALL depth 2. Best by depth: 2→0.83637, 3→0.83603, 4→0.83603. Param importance: colsample 0.36,
  min_child_weight 0.24, reg_lambda 0.17. Optimum sits at search-space bounds (max_bin=1024 max, colsample≈0.3 min)
  → widen ranges in a 2nd search. Gain vs untuned depth 2: +0.00028.
- Exp 05b: widening bounds found no better region (colsample <0.15 hurts, max_bin 2048/4096 no gain). XGB tuning is at
  its ceiling (~0.8365). v1/v2 OOF corr 0.9995 → averaging them gives nothing: blends need DIFFERENT models.
- Public LB leader on 2026-12-01: 0.83881. Our LB/CV offset on exp 01 was +0.0015 → 05b expected LB ≈ 0.8380; actual 05b LB = 0.83778 (offset +0.0013). Gap to leader ≈ 0.0010.

## Community insights (public notebooks, read 2026-12-01) — ideas only, no code copied
- Original dataset: uditjain13/employee-attrition-and-hr-analytics-2026. Others confirm: useless as rows or as features.
- "Staircase" (goodpjw2008): 1–10 scores have a jump in attrition at EVERY INTEGER (burnout 4.9→5.0 big step);
  generator seems to write numbers as text tokens. monthly_income behaves like 3-digit chunks ("647"+"2").
  → per-VALUE target encoding (computed inside folds with inner folds) beats raw / integer-only encoding.
- Near-additive + pairs (georgymamarin): depth-2 trees > 1-column trees by +0.00056/fold; 3 pairs carry 74% of it:
  engagement×performance_rating, overtime×work_life_balance, engagement×salary_hike. Explicit pair keys HURT trees.
  Starting boosting from a logistic-regression margin (init_score) = +0.00016/fold.
- Single members reported (CV): LGBM 3 leaves + value TE 0.83648, XGB d3 + value TE 0.83647, GAM-start boosting 0.83626,
  RealMLP on token features 0.83616, CatBoost value-token 0.83616, per-value GAM 0.83347, token transformer 0.83387.
  Our 05b (tuned XGB d2, raw) 0.83651 is already at that single-model level.
- Stacks: logistic regression on standardized logits (C≈0.01), validated with NESTED CV. Own 6-member stack:
  CV 0.83686 → LB 0.83830. 21-member public-OOF stack: CV 0.83719 → LB 0.83860. CV→LB offset ≈ +0.0014 everywhere.
  → leader 0.83881 ≈ CV ~0.8374. Our gap is mostly ENSEMBLE DIVERSITY, not single-model strength.
- Methodology note: early stopping on the scored fold slightly inflates OOF; for clean stacking, use fixed n_trees.
- Exp 06/07/10: diversity pays. Stack picks GLM C=0.1 (weakest GLM alone, 0.83504) over C=0.01 (0.83571): less
  regularized = more different from trees = more useful in the blend. Stack of XGB+CatBoost+GLM = 0.83683
  (cf. goodpjw2008's 6-member stack 0.83686 → LB 0.83830).
- Kaggle runner (tools/kaggle_run.py) validated: exp 07 C=0.01 on Kaggle CPU = same OOF AUC 0.83571, same per-fold
  scores, OOF corr 0.9999996 with local -> folds regenerated on Kaggle are identical. ~4 min on Kaggle CPU.
- RealMLP lesson: Pearson corr of logits with XGB = 0.963 looked "diverse", but SPEARMAN = 0.996 (label smoothing squashes
  probas to 0.035–0.948). For AUC, judge diversity with rank correlation. GLM staircase is the truly different member
  (Spearman 0.9925). RealMLP needs ≥ ~0.8362 alone to matter.

## Status at end of session 2026-12-01 (resume Thursday 2026-12-03)
Best: stack 10_stack_3m (05b + 06 + 07 C0.1) nested CV 0.83683, **LB 0.83821**. Leader LB 0.83881.
Running when we stopped (results to collect at the start of next session):
- Kaggle GPU `s6e12-09-realmlp-epochs-3-batch-256-ens-8-d-772d20` = RealMLP custom0 val1 (default arch + value tokens)
- Kaggle GPU `s6e12-05-optuna-xgb-final-v2-1-2-3` = XGB 05b params, seeds 1,2,3 → oof/05b_xgb_tuned_s{1,2,3}
  → collect with `.venv/Scripts/python tools/kaggle_run.py pull <slug>`
- Local: Optuna CatBoost `experiments/06b_optuna_catboost.py tune 25 7200` (study in logs/optuna_06b_cat.db, resumable;
  best params → params/06b_cat_best.json when it ends).
Next steps:
1. Pull both Kaggle kernels; write a seed-averaging helper (average logits of 05b + s1..s3 → new member); restack.
2. CatBoost: if 06b study finished → `06b_optuna_catboost.py final 42 1 2` (push to Kaggle GPU, ~25 min/seed); restack.
3. Other ideas: XGB with per-value target encoding (inside folds), fixed n_trees (no ES on scored fold) for clean OOFs.
4. Submit only if nested CV improves clearly (5 subs/day, reset 01:00 Lyon time).
