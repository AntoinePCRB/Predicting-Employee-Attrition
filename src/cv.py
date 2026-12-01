import numpy as np, pandas as pd
from datetime import date
from sklearn.metrics import roc_auc_score
from src.config import OOF, PREDS, SUBS, ID, TARGET


def run_cv(name, tr, te, features, folds, fit_predict):
    """fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> (va_pred, te_pred). Saves OOF/test preds + submission."""
    y = tr[TARGET].values
    oof = np.zeros(len(tr)); test = np.zeros(len(te)); scores = []
    for k in np.unique(folds):
        tr_idx, va_idx = folds != k, folds == k
        va_pred, te_pred = fit_predict(tr.loc[tr_idx, features], y[tr_idx],
                                       tr.loc[va_idx, features], y[va_idx], te[features])
        oof[va_idx] = va_pred; test += te_pred / len(np.unique(folds))
        scores.append(roc_auc_score(y[va_idx], va_pred))
        print(f"  fold {k}: {scores[-1]:.5f}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"{name}: OOF AUC {auc:.5f} | folds {np.mean(scores):.5f} ± {np.std(scores):.5f}")
    for d in (OOF, PREDS, SUBS): d.mkdir(exist_ok=True)
    np.save(OOF / f"{name}.npy", oof); np.save(PREDS / f"{name}.npy", test)
    sub = SUBS / f"{date.today():%Y%m%d}_{name}_cv{auc:.5f}.csv"
    pd.DataFrame({ID: te[ID], TARGET: test}).to_csv(sub, index=False)
    print("submission:", sub.name)
    return auc, oof, test
