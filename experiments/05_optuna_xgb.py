"""Optuna tuning of a SHALLOW XGBoost (exp 04 showed depth 2-3 is the sweet spot).

Usage:
  .venv/Scripts/python experiments/05_optuna_xgb.py tune [n_trials]   # search (lr fixed at 0.1 for speed)
  .venv/Scripts/python experiments/05_optuna_xgb.py final             # 5-fold CV with best params, lower lr
The study is stored in logs/optuna_05_xgb.db -> 'tune' can be stopped and resumed.
"""
import sys, json, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, optuna, xgboost as xgb
from sklearn.metrics import roc_auc_score
from src.config import ID, TARGET, SEED, ROOT
from src.data import load, get_folds
from src.models import XGB_BASE, xgb_fit_predict
from src.cv import run_cv

STUDY, DB = "05_xgb_shallow", f"sqlite:///{(ROOT / 'logs' / 'optuna_05_xgb.db').as_posix()}"
BEST_JSON = ROOT / "params" / "05_xgb_best.json"

tr, te = load(); folds = get_folds(tr)
features = [c for c in tr.columns if c not in (ID, TARGET)]
X, y = tr[features], tr[TARGET].values


def objective(trial):
    p = {**XGB_BASE,
         "max_depth": trial.suggest_int("max_depth", 2, 4),
         "min_child_weight": trial.suggest_float("min_child_weight", 1, 1000, log=True),
         "subsample": trial.suggest_float("subsample", 0.5, 1.0),
         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
         "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
         "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 100, log=True),
         "gamma": trial.suggest_float("gamma", 1e-4, 5, log=True),
         "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512, 1024]),
         "learning_rate": 0.1, "early_stopping_rounds": 200}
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


def tune(n_trials):
    study = optuna.create_study(study_name=STUDY, storage=DB, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    if len(study.trials) == 0:   # warm start: exp 04 depth-2 settings (CV 0.83609)
        study.enqueue_trial({"max_depth": 2, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.7,
                             "reg_lambda": 1.0, "reg_alpha": 1e-3, "gamma": 1e-4, "max_bin": 256})
    study.optimize(objective, n_trials=n_trials)
    b = study.best_trial
    print(f"\nBEST trial #{b.number}: {b.value:.5f}\n{json.dumps(b.params, indent=2)}\nbest_iters={b.user_attrs.get('best_iters')}")
    BEST_JSON.write_text(json.dumps({"cv_mean_fold_auc_lr0.1": b.value, "params": b.params}, indent=2))


def final():
    best = json.loads(BEST_JSON.read_text())["params"]
    p = {**XGB_BASE, **best, "learning_rate": 0.03, "early_stopping_rounds": 500}
    run_cv("05_xgb_tuned", tr, te, features, folds, xgb_fit_predict(p))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    tune(int(sys.argv[2]) if len(sys.argv) > 2 else 60) if mode == "tune" else final()
