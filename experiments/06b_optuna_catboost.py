"""Optuna tuning of the CatBoost value-token model (exp 06 was run with untuned settings and is already the
heaviest member of the stack).

Usage:
  .venv/Scripts/python experiments/06b_optuna_catboost.py tune [n_trials] [timeout_s]  # folds 0-2, lr 0.12
  .venv/Scripts/python experiments/06b_optuna_catboost.py final [seed ...]             # 5 folds, lr 0.06
Speed tricks: the search uses 3 of the 5 folds, a higher learning rate and median pruning after each fold.
"""
import sys, json, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, optuna
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from src.config import TARGET, SEED, ROOT
from src.data import load, get_folds
from src.features import catboost_value_tokens
from src.cv import run_cv

DB = f"sqlite:///{(ROOT / 'logs' / 'optuna_06b_cat.db').as_posix()}"
BEST_JSON = ROOT / "params" / "06b_cat_best.json"
BASE = dict(iterations=20000, eval_metric="AUC", od_type="Iter", random_seed=SEED, task_type="GPU", devices="0",
            verbose=0)

tr, te = load(); folds = get_folds(tr)
tr, te, features, cat_feats = catboost_value_tokens(tr, te)
X, y = tr[features], tr[TARGET].values


def fit(p, X_tr, y_tr, X_va, y_va):
    m = CatBoostClassifier(**p)
    m.fit(Pool(X_tr, y_tr, cat_features=cat_feats), eval_set=Pool(X_va, y_va, cat_features=cat_feats),
          use_best_model=True)
    return m


def objective(trial):
    p = {**BASE, "learning_rate": 0.12, "od_wait": 200,
         "depth": trial.suggest_int("depth", 4, 8),
         "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 100, log=True),
         "random_strength": trial.suggest_float("random_strength", 0.1, 20, log=True),
         "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 3),
         "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 3),
         "border_count": trial.suggest_categorical("border_count", [64, 128, 254])}
    scores = []
    for k in range(3):
        tr_idx, va_idx = folds != k, folds == k
        m = fit(p, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx])
        scores.append(roc_auc_score(y[va_idx], m.predict_proba(Pool(X[va_idx], cat_features=cat_feats))[:, 1]))
        trial.report(float(np.mean(scores)), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.mean(scores))


def tune(n_trials, timeout):
    study = optuna.create_study(study_name="06b_cat", storage=DB, load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    if len(study.trials) == 0:   # warm start: exp 06 settings
        study.enqueue_trial({"depth": 6, "l2_leaf_reg": 3, "random_strength": 1, "bagging_temperature": 1,
                             "max_ctr_complexity": 2, "border_count": 254})
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    b = study.best_trial
    print(f"\nBEST trial #{b.number}: {b.value:.5f}\n{json.dumps(b.params, indent=2)}")
    BEST_JSON.write_text(json.dumps({"cv_mean_auc_folds012_lr0.12": b.value, "params": b.params}, indent=2))


def final(seeds):
    best = json.loads(BEST_JSON.read_text())["params"]
    for seed in seeds or [SEED]:
        p = {**BASE, **best, "learning_rate": 0.06, "od_wait": 400, "random_seed": seed}
        def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
            m = fit(p, X_tr, y_tr, X_va, y_va)
            print(f"  best_iter={m.get_best_iteration()}", end="", flush=True)
            return (m.predict_proba(Pool(X_va, cat_features=cat_feats))[:, 1],
                    m.predict_proba(Pool(X_te, cat_features=cat_feats))[:, 1])
        run_cv(f"06b_cat_tuned_s{seed}", tr, te, features, folds, fit_predict)


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune(int(sys.argv[2]) if len(sys.argv) > 2 else 25, int(sys.argv[3]) if len(sys.argv) > 3 else 7200)
    else:
        final([int(a) for a in sys.argv[2:]])
