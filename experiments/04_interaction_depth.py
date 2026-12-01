"""Diagnostic: how much do feature INTERACTIONS matter?
XGBoost with max_depth=d can only model interactions of up to d variables. depth=1 => purely additive model.
If depth 1 ~= depth 6, the target is (almost) additive -> favour simple/regularised models."""
import sys, time; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from src.config import ID, TARGET
from src.data import load, get_folds
from src.models import XGB_BASE, xgb_fit_predict
from src.cv import run_cv

tr, te = load(); folds = get_folds(tr)
features = [c for c in tr.columns if c not in (ID, TARGET)]
depths = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 6]
res = {}
for d in depths:
    t = time.time(); print(f"\n=== depth {d}", flush=True)
    res[d], _, _ = run_cv(f"04_xgb_depth{d}", tr, te, features, folds, xgb_fit_predict({**XGB_BASE, "max_depth": d}))
    print(f"  ({(time.time() - t) / 60:.1f} min)", flush=True)
print("\nSUMMARY (LGBM baseline 01 = 0.83532)")
for d, v in res.items():
    print(f"depth {d}: {v:.5f}  ({v - 0.83532:+.5f} vs LGBM baseline)")
