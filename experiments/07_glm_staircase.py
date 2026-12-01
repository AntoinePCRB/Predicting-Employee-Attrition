"""Per-value 'staircase' GLM: a logistic regression whose shape per feature is free.
Design matrix (sparse one-hot), built WITHOUT labels so it can be fitted on train+test values without leakage:
  - one column per exact value of every feature (rare values < MIN_FREQ grouped)  -> draws the staircase exactly
  - one column per integer part of every decimal feature                          -> shares strength inside a step
  - the raw numerics, standardized                                                -> the smooth overall trend
L2 regularisation (C) keeps the thousands of per-value weights from chasing noise.
It is an ADDITIVE model (no interactions at all): weaker alone, but very different from trees -> ensemble member."""
import sys, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from src.config import ID, TARGET, CAT_COLS
from src.data import load, get_folds
from src.cv import run_cv

MIN_FREQ = 30
tr, te = load(); folds = get_folds(tr)
num = [c for c in tr.columns if c not in CAT_COLS + [ID, TARGET]]
dec = [c for c in num if (tr[c] % 1 != 0).any()]
allx = pd.concat([tr.drop(columns=TARGET), te], ignore_index=True)

blocks_cat = allx[CAT_COLS + num].astype(str)
blocks_cat = blocks_cat.join(np.floor(allx[dec]).astype(int).astype(str).add_suffix("_int"))
ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_FREQ, sparse_output=True, dtype=np.float32)
M = sp.hstack([ohe.fit_transform(blocks_cat),
               sp.csr_matrix(StandardScaler().fit_transform(allx[num]).astype(np.float32))]).tocsr()
M_tr, M_te = M[:len(tr)], M[len(tr):]
print("design matrix:", M.shape, flush=True)

for d in (tr, te): d["_row"] = np.arange(len(d))

def make_fit_predict(C):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        m = LogisticRegression(C=C, max_iter=2000, tol=1e-5)
        m.fit(M_tr[X_tr["_row"].values], y_tr)
        return (m.predict_proba(M_tr[X_va["_row"].values])[:, 1], m.predict_proba(M_te[X_te["_row"].values])[:, 1])
    return fit_predict

for C in [float(a) for a in sys.argv[1:]] or [0.01, 0.03, 0.1]:
    print(f"\n=== C={C}", flush=True)
    run_cv(f"07_glm_staircase_C{C}", tr, te, ["_row"], folds, make_fit_predict(C))
