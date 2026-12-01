import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import DATA, TARGET, CAT_COLS, ID

tr = pd.read_csv(DATA / "train.csv"); te = pd.read_csv(DATA / "test.csv")
print(tr.shape, te.shape)
print("target:", tr[TARGET].value_counts(normalize=True).round(4).to_dict())
print("missing train:", tr.isna().sum()[lambda s: s > 0].to_dict(), "| test:", te.isna().sum()[lambda s: s > 0].to_dict())
print("duplicates (features):", tr.drop(columns=[ID, TARGET]).duplicated().sum())
y = (tr[TARGET] == "Yes").astype(int)
num = [c for c in tr.columns if c not in CAT_COLS + [ID, TARGET]]
print("\nNUMERIC: nunique | train mean | test mean | attr rate corr")
for c in num:
    print(f"{c:32s} {tr[c].nunique():6d} {tr[c].mean():10.2f} {te[c].mean():10.2f} {tr[c].corr(y):+.3f}")
print("\nCATEGORICAL: level -> share, attrition rate")
for c in CAT_COLS:
    g = tr.groupby(c)[TARGET].agg(n="size", rate=lambda s: (s == "Yes").mean())
    print(f"-- {c} (test unseen: {set(te[c].unique()) - set(tr[c].unique())})")
    print(g.assign(share=g.n / len(tr)).round(3).to_string())
