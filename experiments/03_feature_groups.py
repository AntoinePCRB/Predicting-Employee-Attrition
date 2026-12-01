"""Ablation: baseline LightGBM (exp 01) + ONE feature group at a time. Compare to 01 (CV 0.83532)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from src.config import ID, TARGET
from src.data import load, load_original, get_folds
from src.features import add_ratios, add_score_combos, add_orig_target_rates, add_num_as_cat
from src.models import lgbm_fit_predict
from src.cv import run_cv

GROUPS = {
    "03a_ratios": lambda tr, te, o: add_ratios(tr, te),
    "03b_score_combos": lambda tr, te, o: add_score_combos(tr, te),
    "03c_orig_rates": lambda tr, te, o: add_orig_target_rates(tr, te, o),
    "03d_num_as_cat": lambda tr, te, o: add_num_as_cat(tr, te),
}
todo = sys.argv[1:] or list(GROUPS)
results = {}
for name in todo:
    tr, te = load(); orig = load_original(tr); folds = get_folds(tr)
    base = [c for c in tr.columns if c not in (ID, TARGET)]
    tr, te, new = GROUPS[name](tr, te, orig)
    print(f"\n=== {name}: +{len(new)} features: {new}", flush=True)
    results[name], _, _ = run_cv(name, tr, te, base + new, folds, lgbm_fit_predict())
print("\nSUMMARY (baseline 01 = 0.83532)")
for k, v in results.items():
    print(f"{k:20s} {v:.5f}  ({v - 0.83532:+.5f})")
