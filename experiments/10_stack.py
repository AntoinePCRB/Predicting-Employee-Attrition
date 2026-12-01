"""Stacking: logistic regression on the members' standardized logits, validated with NESTED CV.

Why nested: members' OOF predictions are themselves out-of-fold, but the stacker's weights are learned from them.
Scoring the stacker on the same rows it was fitted on would be optimistic -> we score it on a SECOND, different
5-fold split (seed 2026): fit weights on 4/5 of the OOF rows, score the remaining 1/5.

Usage: .venv/Scripts/python experiments/10_stack.py [member1 member2 ...]   (default: greedy forward selection
       over every oof/*.npy that has a matching preds/*.npy)
"""
import sys, warnings; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from datetime import date
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from src.config import DATA, OOF, PREDS, SUBS, ID, TARGET

y = pd.read_csv(DATA / "train.csv", usecols=[TARGET])[TARGET].eq("Yes").astype(int).values
test_ids = pd.read_csv(DATA / "test.csv", usecols=[ID])[ID].values
C, OUTER = 0.01, list(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def load_members(names):
    O = np.column_stack([logit(np.load(OOF / f"{n}.npy")) for n in names])
    T = np.column_stack([logit(np.load(PREDS / f"{n}.npy")) for n in names])
    mu, sd = O.mean(0), O.std(0)
    return (O - mu) / sd, (T - mu) / sd


def nested_auc(O):
    pred = np.zeros(len(y))
    for fit_idx, score_idx in OUTER:
        lr = LogisticRegression(C=C, max_iter=1000).fit(O[fit_idx], y[fit_idx])
        pred[score_idx] = lr.decision_function(O[score_idx])
    return roc_auc_score(y, pred)


available = sorted(p.stem for p in OOF.glob("*.npy") if (PREDS / p.name).exists())
single = {n: roc_auc_score(y, np.load(OOF / f"{n}.npy")) for n in available}
print("Members (OOF AUC):"); [print(f"  {n:28s} {v:.5f}") for n, v in sorted(single.items(), key=lambda kv: -kv[1])]

if len(sys.argv) > 1:
    chosen = sys.argv[1:]
else:   # greedy forward selection: start from the best single model, add the member that helps the nested AUC most
    chosen = [max(single, key=single.get)]; best = nested_auc(load_members(chosen)[0])
    print(f"\nGreedy selection (nested CV AUC, C={C}):\n  start  {chosen[0]:28s} {best:.5f}")
    while True:
        cand = {n: nested_auc(load_members(chosen + [n])[0]) for n in available if n not in chosen}
        if not cand: break
        n, v = max(cand.items(), key=lambda kv: kv[1])
        if v - best < 0.00002: print(f"  stop   (best addition {n} {v - best:+.5f})"); break
        chosen.append(n); best = v; print(f"  add    {n:28s} {v:.5f}")

O, T = load_members(chosen)
auc = nested_auc(O)
lr = LogisticRegression(C=C, max_iter=1000).fit(O, y)
print(f"\nSTACK of {len(chosen)}: nested CV AUC {auc:.5f} (best single {max(single[n] for n in chosen):.5f})")
print("weights:", {n: round(w, 3) for n, w in zip(chosen, lr.coef_[0])})
print("corr of member logits:\n", pd.DataFrame(O, columns=chosen).corr().round(4).to_string())
name = f"10_stack_{len(chosen)}m"
SUBS.mkdir(exist_ok=True)
sub = SUBS / f"{date.today():%Y%m%d}_{name}_cv{auc:.5f}.csv"
pd.DataFrame({ID: test_ids, TARGET: 1 / (1 + np.exp(-lr.decision_function(T)))}).to_csv(sub, index=False)
print("members:", chosen, "\nsubmission:", sub.name)
