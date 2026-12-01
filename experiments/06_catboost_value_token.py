"""CatBoost 'value-token': every numeric column is ALSO given as a categorical token (its exact value as text).
Why: the data has a 'staircase' (attrition jumps at integer values of the 1-10 scores) and many exact values carry
their own rate. CatBoost turns categorical tokens into ordered target statistics (leak-free per-value encoding)
and, with max_ctr_complexity=2, into statistics of PAIRS of values -> a different view of the signal than XGBoost.
Goal: a strong but DIFFERENT member for the ensemble."""
import sys, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from catboost import CatBoostClassifier, Pool
from src.config import ID, TARGET, CAT_COLS, SEED
from src.data import load, get_folds
from src.cv import run_cv

tr, te = load(); folds = get_folds(tr)
num = [c for c in tr.columns if c not in CAT_COLS + [ID, TARGET]]
for d in (tr, te):
    for c in CAT_COLS:
        d[c] = d[c].astype(str)
    for c in num:
        d[f"{c}_tok"] = d[c].astype(str)
cat_feats = CAT_COLS + [f"{c}_tok" for c in num]
features = num + cat_feats

params = dict(iterations=20000, learning_rate=0.06, depth=6, l2_leaf_reg=3, max_ctr_complexity=2,
              border_count=254, eval_metric="AUC", od_type="Iter", od_wait=400, random_seed=SEED,
              task_type="GPU", devices="0", verbose=0)

def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    m = CatBoostClassifier(**params)
    m.fit(Pool(X_tr, y_tr, cat_features=cat_feats), eval_set=Pool(X_va, y_va, cat_features=cat_feats),
          use_best_model=True)
    print(f"  best_iter={m.get_best_iteration()}", end="", flush=True)
    return m.predict_proba(Pool(X_va, cat_features=cat_feats))[:, 1], m.predict_proba(Pool(X_te, cat_features=cat_feats))[:, 1]

run_cv("06_catboost_value_token", tr, te, features, folds, fit_predict)
