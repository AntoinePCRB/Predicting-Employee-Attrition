"""XGBoost that STARTS from the staircase GLM (boosting from an initial margin).
In each fold: fit the per-value logistic regression (exp 07) on the training rows, then give its logit as
`base_margin` to XGBoost. The trees no longer have to rebuild the per-value staircase: they only learn what the
additive model misses (mainly the pairwise interactions). Same XGB params as 05b (tuned, depth 2, lr 0.03).
Usage: .venv/Scripts/python experiments/08_xgb_glm_start.py [C]"""
import sys, json, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from src.config import ID, TARGET, ROOT
from src.data import load, get_folds
from src.features import staircase_design
from src.models import XGB_BASE
from src.cv import run_cv

C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
tr, te = load(); folds = get_folds(tr)
features = [c for c in tr.columns if c not in (ID, TARGET)]
M_tr, M_te = staircase_design(tr, te)
for d in (tr, te): d["_row"] = np.arange(len(d))
best = json.loads((ROOT / "params" / "05b_xgb_best.json").read_text())["params"]
p = {**XGB_BASE, **best, "learning_rate": 0.03, "early_stopping_rounds": 500}

def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    r_tr, r_va, r_te = X_tr.pop("_row").values, X_va.pop("_row").values, X_te.pop("_row").values
    glm = LogisticRegression(C=C, max_iter=2000, tol=1e-5).fit(M_tr[r_tr], y_tr)
    m_tr, m_va, m_te = (glm.decision_function(M_tr[r_tr]), glm.decision_function(M_tr[r_va]),
                        glm.decision_function(M_te[r_te]))
    m = xgb.XGBClassifier(**p)
    m.fit(X_tr, y_tr, base_margin=m_tr, eval_set=[(X_va, y_va)], base_margin_eval_set=[m_va], verbose=False)
    print(f"  best_iter={m.best_iteration}", end="", flush=True)
    return m.predict_proba(X_va, base_margin=m_va)[:, 1], m.predict_proba(X_te, base_margin=m_te)[:, 1]

run_cv(f"08_xgb_glm_start_C{C}", tr, te, features + ["_row"], folds, fit_predict)
