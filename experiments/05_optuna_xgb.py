"""Optuna tuning of a SHALLOW XGBoost (exp 04 showed depth 2-3 is the sweet spot).

Usage:
  .venv/Scripts/python experiments/05_optuna_xgb.py tune  v1 [n_trials]   # search space v1 (lr fixed 0.1)
  .venv/Scripts/python experiments/05_optuna_xgb.py tune  v2 [n_trials]   # widened search around v1's optimum
  .venv/Scripts/python experiments/05_optuna_xgb.py final v1|v2 [seed ...] # 5-fold CV with best params, lr 0.03
                                                                         # (one run per seed -> <exp>_s<seed>)
Each space has its own study DB in logs/ -> 'tune' can be stopped and resumed.
"""
import sys, json, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, optuna, xgboost as xgb
from sklearn.metrics import roc_auc_score
from src.config import ID, TARGET, SEED, ROOT
from src.data import load, get_folds
from src.models import XGB_BASE, xgb_fit_predict
from src.cv import run_cv


def space_v1(t):
    return {"max_depth": t.suggest_int("max_depth", 2, 4),
            "min_child_weight": t.suggest_float("min_child_weight", 1, 1000, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 100, log=True),
            "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 100, log=True),
            "gamma": t.suggest_float("gamma", 1e-4, 5, log=True),
            "max_bin": t.suggest_categorical("max_bin", [128, 256, 512, 1024])}


def space_v2(t):
    """v1's best sat on the bounds of colsample (0.33 vs min 0.3), max_bin (1024 = max),
    reg_lambda (84 vs max 100) and min_child_weight (1.3 vs min 1) -> widen those; depth fixed at 2."""
    return {"min_child_weight": t.suggest_float("min_child_weight", 0.05, 20, log=True),
            "subsample": t.suggest_float("subsample", 0.4, 0.9),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.08, 0.5),
            "reg_lambda": t.suggest_float("reg_lambda", 10, 2000, log=True),
            "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "gamma": t.suggest_float("gamma", 1e-4, 0.1, log=True),
            "max_bin": t.suggest_categorical("max_bin", [512, 1024, 2048, 4096])}


SPACES = {
    "v1": dict(space=space_v1, fixed={}, study="05_xgb_shallow", db="optuna_05_xgb.db",
               json="05_xgb_best.json", exp="05_xgb_tuned",
               warm={"max_depth": 2, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.7,
                     "reg_lambda": 1.0, "reg_alpha": 1e-3, "gamma": 1e-4, "max_bin": 256}),   # exp 04 depth 2
    "v2": dict(space=space_v2, fixed={"max_depth": 2}, study="05b_xgb_shallow_wide", db="optuna_05b_xgb.db",
               json="05b_xgb_best.json", exp="05b_xgb_tuned",
               warm={"min_child_weight": 1.272, "subsample": 0.670, "colsample_bytree": 0.328,   # v1 best (#54)
                     "reg_lambda": 84.04, "reg_alpha": 0.290, "gamma": 0.00102, "max_bin": 1024}),
}

tr, te = load(); folds = get_folds(tr)
features = [c for c in tr.columns if c not in (ID, TARGET)]
X, y = tr[features], tr[TARGET].values


def make_objective(cfg):
    def objective(trial):
        p = {**XGB_BASE, **cfg["fixed"], **cfg["space"](trial), "learning_rate": 0.1, "early_stopping_rounds": 200}
        scores, iters = [], []
        for k in range(5):
            tr_idx, va_idx = folds != k, folds == k
            m = xgb.XGBClassifier(**p)
            m.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])], verbose=False)
            scores.append(roc_auc_score(y[va_idx], m.predict_proba(X[va_idx])[:, 1])); iters.append(m.best_iteration)
            trial.report(float(np.mean(scores)), k)      # running mean -> lets the pruner stop bad trials early
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("best_iters", iters)
        return float(np.mean(scores))
    return objective


def tune(cfg, n_trials):
    study = optuna.create_study(study_name=cfg["study"], storage=f"sqlite:///{(ROOT / 'logs' / cfg['db']).as_posix()}",
                                load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    if len(study.trials) == 0:
        study.enqueue_trial(cfg["warm"])
    study.optimize(make_objective(cfg), n_trials=n_trials)
    b = study.best_trial
    print(f"\nBEST trial #{b.number}: {b.value:.5f}\n{json.dumps(b.params, indent=2)}\nbest_iters={b.user_attrs.get('best_iters')}")
    (ROOT / "params" / cfg["json"]).write_text(json.dumps(
        {"cv_mean_fold_auc_lr0.1": b.value, "params": {**cfg["fixed"], **b.params}}, indent=2))


def final(cfg, seeds=()):
    best = json.loads((ROOT / "params" / cfg["json"]).read_text())["params"]
    for seed in seeds or [None]:
        p = {**XGB_BASE, **best, "learning_rate": 0.03, "early_stopping_rounds": 500}
        if seed is not None:
            p["random_state"] = seed
        run_cv(cfg["exp"] + (f"_s{seed}" if seed is not None else ""), tr, te, features, folds, xgb_fit_predict(p))


if __name__ == "__main__":
    mode, ver = sys.argv[1], sys.argv[2]
    if mode == "tune":
        tune(SPACES[ver], int(sys.argv[3]) if len(sys.argv) > 3 else 60)
    else:
        final(SPACES[ver], [int(a) for a in sys.argv[3:]])
