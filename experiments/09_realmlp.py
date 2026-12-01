"""RealMLP (pytabkit): a modern MLP for tabular data -> a member of a different NATURE than trees and GLMs.

A neural net cannot cut a number exactly at an integer by itself, so we hand it the 'staircase' as tokens:
  - integer part of every decimal feature, as a categorical (burnout 4.9 -> '4')
  - monthly_income's leading 3-digit chunk (6472 -> '4d_647'), as a categorical
  - the raw numerics are kept (RealMLP embeds them with PLR embeddings) + the original categoricals
Few epochs are enough with 560k rows; n_ens networks are trained together and averaged.
Usage: .venv/Scripts/python experiments/09_realmlp.py [key=value ...]
  keys: seed (42), epochs (4), batch (512), ens (4), dec (0: also give the DECIMAL digit of every decimal feature
        as a categorical token), width (256), lr (None = RealMLP default),
        custom (1: our architecture overrides; 0: RealMLP's tuned defaults), val (0: also give every numeric with
        <= 100 distinct values as an EXACT-VALUE categorical token -> per-value embeddings, like CatBoost's view)"""
import sys, warnings, time; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from pytabkit import RealMLP_TD_Classifier
from src.config import ID, TARGET, CAT_COLS
from src.data import load, get_folds
from src.cv import run_cv

CFG = {"seed": 42, "epochs": 4, "batch": 512, "ens": 4, "dec": 0, "width": 256, "lr": None, "custom": 1, "val": 0}
for a in sys.argv[1:]:
    k, v = a.split("="); CFG[k] = float(v) if k == "lr" else int(v)
SEED, EPOCHS = CFG["seed"], CFG["epochs"]
tr, te = load(); folds = get_folds(tr)
num = [c for c in tr.columns if c not in CAT_COLS + [ID, TARGET]]
dec = [c for c in num if (tr[c] % 1 != 0).any()]
tok_cols = []
for c in dec:
    levels = sorted(np.floor(pd.concat([tr[c], te[c]])).astype(int).unique())
    for d in (tr, te):
        d[f"{c}_int"] = pd.Categorical(np.floor(d[c]).astype(int), categories=levels)
    tok_cols.append(f"{c}_int")
    if CFG["dec"]:
        for d in (tr, te):
            d[f"{c}_dec"] = pd.Categorical(np.round(d[c] * 10).astype(int) % 10, categories=list(range(10)))
        tok_cols.append(f"{c}_dec")

if CFG["val"]:
    for c in num:
        if tr[c].nunique() <= 100:
            levels = sorted(pd.concat([tr[c], te[c]]).unique())
            for d in (tr, te):
                d[f"{c}_val"] = pd.Categorical(d[c], categories=levels)
            tok_cols.append(f"{c}_val")


def income_chunk(s):
    n = s.astype(int).astype(str)
    return n.str.len().astype(str) + "d_" + n.str[:3]

levels = sorted(pd.concat([income_chunk(tr["monthly_income"]), income_chunk(te["monthly_income"])]).unique())
for d in (tr, te):
    d["income_chunk"] = pd.Categorical(income_chunk(d["monthly_income"]), categories=levels)
tok_cols.append("income_chunk")
cats = CAT_COLS + tok_cols
features = num + cats
print(f"{len(num)} numeric + {len(cats)} categorical features; cuda={torch.cuda.is_available()}", flush=True)

params = dict(device="cuda", random_state=SEED, verbosity=0, val_metric_name="1-auc_ovr",
              n_epochs=EPOCHS, batch_size=CFG["batch"], n_ens=CFG["ens"], use_early_stopping=False)
if CFG["custom"]:
    params.update(hidden_sizes=[CFG["width"]] * 3, p_drop=0.05, embedding_size=8, max_one_hot_cat_size=16)
if CFG["lr"]:
    params["lr"] = CFG["lr"]

def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    t = time.time()
    m = RealMLP_TD_Classifier(**params)
    m.fit(X_tr, y_tr, X_va, y_va, cat_col_names=cats)
    out = m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    print(f"  ({(time.time() - t) / 60:.1f} min)", end="", flush=True)
    torch.cuda.empty_cache()
    return out

tag = "_".join(f"{k}{v}" for k, v in CFG.items() if v is not None)
print("config:", CFG, flush=True)
run_cv(f"09_realmlp_{tag}", tr, te, features, folds, fit_predict)
