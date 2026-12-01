"""Baseline: LightGBM, raw features, native categorical handling, early stopping on the val fold."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import lightgbm as lgb
from src.config import ID, TARGET, SEED
from src.data import load, get_folds
from src.cv import run_cv

tr, te = load()
folds = get_folds(tr)
features = [c for c in tr.columns if c not in (ID, TARGET)]

params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
              n_estimators=5000, random_state=SEED, verbose=-1)

def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    m = lgb.LGBMClassifier(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
          callbacks=[lgb.early_stopping(200, verbose=False)])
    print(f"  best_iter={m.best_iteration_}", end="")
    return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]

run_cv("01_lgbm_baseline", tr, te, features, folds, fit_predict)
