import warnings
import lightgbm as lgb
from src.config import SEED

warnings.filterwarnings("ignore", message=".*eval_set.*")

LGBM_BASE = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                 n_estimators=5000, random_state=SEED, verbose=-1)


def lgbm_fit_predict(params=LGBM_BASE, early_stop=200):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
              callbacks=[lgb.early_stopping(early_stop, verbose=False)])
        print(f"  best_iter={m.best_iteration_}", end="")
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    return fit_predict


XGB_BASE = dict(n_estimators=20000, learning_rate=0.1, max_depth=6, min_child_weight=10,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                enable_categorical=True, eval_metric="auc", early_stopping_rounds=300,
                random_state=SEED, device="cuda")


def xgb_fit_predict(params=XGB_BASE):
    import xgboost as xgb

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        m = xgb.XGBClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        print(f"  best_iter={m.best_iteration}", end="")
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    return fit_predict
