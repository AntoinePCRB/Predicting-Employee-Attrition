# CLAUDE.md — Kaggle Playground S6E12: Predicting Employee Attrition

We are competing together in this competition. Read this file at the start of every session,
then read `EXPERIMENTS.md` (the running log) before proposing anything new.

## Competition facts

- URL: https://www.kaggle.com/competitions/playground-series-s6e12
- Task: binary classification, predict probability of `attrition` per `id`.
- Metric: **ROC AUC** → only the *ranking* of predictions matters. No calibration needed;
  rank-averaging is a valid way to blend models.
- Submission: CSV with header `id,attrition`, one row per test id, probabilities (floats).
  Test ids start at 699689 (so train is likely ~700k rows, ids 0..699688 — verify on download).
- Timeline: started 2026-12-01, final deadline **2026-12-31 23:59 UTC**.
  At the end, we must **select 2 final submissions** on Kaggle (pick one safest-by-CV, one best blend).
- Data is synthetic, generated from the "Employee Attrition & HR Analytics 2026" dataset, saved at
  `data/original/employee_attrition_hr_2026.csv` (5k rows, same columns + `employee_id`). Load it with
  `src.data.load_original(tr)`. Appending it as extra rows did NOT help (exp 02); see EXPERIMENTS.md.

## Ground rules

1. **Trust local CV, not the public LB.** Public LB is a small slice of test; final ranking uses
   the private LB. A change is "better" only if out-of-fold (OOF) AUC improves.
2. **One fixed CV scheme for everything**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
   on train only. Fold assignments saved to `data/folds.csv` so every model uses identical splits
   (required for valid OOF blending/stacking).
3. If original data is added, add it **only to the training part of each fold**, never to validation
   — validation must stay on competition train rows so CV mirrors the test distribution.
4. Every experiment saves: OOF predictions (`oof/<exp_name>.npy`), test predictions
   (`preds/<exp_name>.npy`), and a line in `EXPERIMENTS.md` with CV AUC (mean ± std across folds),
   and LB score if submitted.
5. Fit any target/frequency encoding **inside folds** to avoid leakage.
6. Don't submit to Kaggle or commit/push without the user saying so. Kaggle allows a limited number of
   submissions per day — don't waste them on changes that didn't improve CV.
7. The user is learning/practicing and prefers **French**: explain choices didactically (which model,
   why, why not the alternatives) and prefer clear, reproducible scripts over notebook spaghetti.

## Environment (as of 2026-12-01)

- Windows 11, Git Bash + PowerShell. Python 3.12.4 (system install, no conda/uv found).
- GPU: NVIDIA RTX 3060 Laptop (6 GB VRAM), driver 621.40 (updated 2026-12-01) → XGBoost GPU works
  (`XGB_BASE` uses device="cuda", ~4x faster than CPU) and CatBoost sees 1 GPU (`task_type="GPU"`).
  LightGBM on CPU is fine. Note: exp 04 was run on CPU; GPU results differ very slightly (not bit-identical).
- Project venv: `.venv/` → run scripts with `.venv/Scripts/python experiments/<script>.py` from repo root.
  Deps in `requirements.txt` (sklearn 1.9, lightgbm 4.7, xgboost 3.4, catboost 1.2, optuna 5.1, pandas 3.1,
  pytabkit 1.8). PyTorch CUDA build: `pip install torch --index-url https://download.pytorch.org/whl/cu128` (2.11).
- Data already in `data/` (downloaded manually). Kaggle CLI 2.2.5 in venv, token at `~/.kaggle/access_token`
  (must be plain ASCII, no BOM/newline). Never print or read the token's contents.

## Project layout

```
data/            raw competition files (train.csv, test.csv, sample_submission.csv),
                 original dataset, folds.csv      — git-ignored
src/             config.py (paths, seed, CAT_COLS), data.py (load() -> target 0/1 + categoricals;
                 get_folds() -> cached folds.csv), cv.py (run_cv(name, tr, te, features, folds, fit_predict)
                 saves oof/preds/submission and prints AUC). Future: features.py
experiments/     one script per experiment family, e.g. 01_baseline_lgbm.py; 10_stack.py = nested-CV LR stacker
tools/           kaggle_run.py: push an experiment as a PRIVATE Kaggle kernel (CPU or --gpu, --pip pkgs),
                 `status <slug>`, `pull <slug>` -> copies oof/preds/submissions back. Kaggle user: antoinepcrb
build/           generated Kaggle bundles — git-ignored
notebooks/       EDA only
oof/  preds/     saved .npy predictions per experiment  — git-ignored
submissions/     submission CSVs named <date>_<exp_name>_cv<auc>.csv — git-ignored
EXPERIMENTS.md   experiment log (source of truth for what worked)
```

## Roadmap

1. Setup: venv, requirements, data download, folds.csv.
2. EDA: shapes, dtypes, target balance, missing values, cardinality, train/test distribution shift
   (adversarial validation), compare with original dataset.
3. Baselines: LightGBM / XGBoost / CatBoost with defaults → first submission.
4. Feature engineering: categorical handling (native cat vs. target/count encoding), numeric
   features treated as categorical (common win on synthetic Playground data), interactions, ratios.
5. Add original data; tune with Optuna (on fixed folds).
6. Diversity: logistic regression on encoded features, NN/TabM-style model, different seeds.
   When we reach RealMLP/NNs: build a small tool to push experiments as Kaggle kernels (`kaggle kernels push`,
   GPU 16 GB) and pull back oof/preds. **Tell the user before starting to build it** (agreed 2026-12-01).
7. Ensembling: rank-average / hill climbing / logistic-regression stacker on OOF predictions.
8. Final selection of 2 submissions.
9. **End-of-competition wrap-up (agreed with the user 2026-12-01):** write a synthesis of everything done
   (what worked, what didn't, why) and turn `src/` + the workflow into a reusable template/playbook for the
   next Playground competitions. Keep notes along the way in EXPERIMENTS.md so this is easy.

## Session start checklist

1. Read this file and `EXPERIMENTS.md`.
2. `git status` / `git log --oneline -10` to see where we left off.
3. Report: current best CV, best LB, what's next on the roadmap. Then ask/continue.
4. Update this file when a fact here changes (env, layout, discovered original dataset, etc.).
