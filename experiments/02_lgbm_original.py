"""Same LightGBM as 01, + original 5k rows appended to the TRAIN part of every fold (never validation).
Variant a: plain append. Variant b: append + is_original flag (0 for competition rows)."""
import sys, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", category=DeprecationWarning)
import pandas as pd, lightgbm as lgb
from src.config import ID, TARGET, SEED
from src.data import load, load_original, get_folds
from src.cv import run_cv

tr, te = load(); orig = load_original(tr); folds = get_folds(tr)
base_feats = [c for c in tr.columns if c not in (ID, TARGET)]
params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
              n_estimators=5000, random_state=SEED, verbose=-1)

def make_fit_predict(feats):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        X_tr = pd.concat([X_tr, orig[feats]], ignore_index=True)
        y_tr = pd.concat([pd.Series(y_tr), orig[TARGET]], ignore_index=True)
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        print(f"  best_iter={m.best_iteration_}", end="")
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    return fit_predict

run_cv("02a_lgbm_orig", tr, te, base_feats, folds, make_fit_predict(base_feats))

for d in (tr, te): d["is_original"] = 0
orig["is_original"] = 1
run_cv("02b_lgbm_orig_flag", tr, te, base_feats + ["is_original"], folds, make_fit_predict(base_feats + ["is_original"]))
