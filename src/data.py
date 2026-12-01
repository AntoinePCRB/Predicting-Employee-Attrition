import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.config import DATA, ID, TARGET, CAT_COLS, SEED, N_FOLDS


def load():
    """Return train, test with target as 0/1 and categoricals as pandas 'category' (shared levels)."""
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    tr[TARGET] = (tr[TARGET] == "Yes").astype(int)
    for c in CAT_COLS:
        levels = sorted(pd.concat([tr[c], te[c]]).astype(str).unique())
        tr[c] = pd.Categorical(tr[c].astype(str), categories=levels)
        te[c] = pd.Categorical(te[c].astype(str), categories=levels)
    return tr, te


def get_folds(tr):
    """Fixed fold assignment, cached in data/folds.csv so all models share identical splits."""
    path = DATA / "folds.csv"
    if path.exists():
        f = pd.read_csv(path)
        assert (f[ID].values == tr[ID].values).all()
        return f["fold"].values
    fold = pd.Series(-1, index=tr.index)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(skf.split(tr, tr[TARGET])):
        fold.iloc[va] = k
    pd.DataFrame({ID: tr[ID], "fold": fold}).to_csv(path, index=False)
    return fold.values


def load_original(tr):
    """Original 5k-row dataset (data/original/), aligned to train columns/dtypes. Target 0/1."""
    o = pd.read_csv(DATA / "original" / "employee_attrition_hr_2026.csv").drop(columns="employee_id")
    o[TARGET] = (o[TARGET] == "Yes").astype(int)
    for c in CAT_COLS:
        o[c] = pd.Categorical(o[c].astype(str), categories=tr[c].cat.categories)
        assert o[c].notna().all(), f"unseen level in original {c}"
    return o
