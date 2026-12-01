"""Feature groups. Each function returns (train, test, new_feature_names) and never looks at train target."""
import numpy as np, pandas as pd
from src.config import TARGET, CAT_COLS, ID

SCORES = ["manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score"]


def _ratio(a, b):
    r = a / b
    return r.replace([np.inf, -np.inf], np.nan)


def add_ratios(tr, te):
    """Group 1: ratios that trees can't build easily with axis-aligned splits."""
    new = []
    for d in (tr, te):
        d["income_per_level"] = d["monthly_income"] / d["job_level"]
        d["promo_stagnation"] = _ratio(d["years_since_promotion"], d["years_at_company"])
        d["tenure_share"] = _ratio(d["years_at_company"], d["total_working_years"])
        d["years_per_company"] = d["total_working_years"] / (d["num_prior_companies"] + 1)
        d["overtime_x_commute"] = d["overtime_hours_per_week"] * d["commute_minutes"]
    new = ["income_per_level", "promo_stagnation", "tenure_share", "years_per_company", "overtime_x_commute"]
    return tr, te, new


def add_score_combos(tr, te):
    """Group 2: combinations of the 4 wellbeing scores (the strongest signals)."""
    for d in (tr, te):
        d["engage_minus_burnout"] = d["engagement_score"] - d["burnout_score"]
        d["support_minus_burnout"] = d["manager_support_score"] - d["burnout_score"]
        d["wlb_minus_burnout"] = d["work_life_balance_score"] - d["burnout_score"]
        d["wellbeing_mean"] = (d["engagement_score"] + d["manager_support_score"]
                               + d["work_life_balance_score"] - d["burnout_score"]) / 4
        d["burnout_x_overtime"] = d["burnout_score"] * d["overtime_hours_per_week"]
    new = ["engage_minus_burnout", "support_minus_burnout", "wlb_minus_burnout", "wellbeing_mean", "burnout_x_overtime"]
    return tr, te, new


def add_orig_target_rates(tr, te, orig, max_card=100, smooth=20):
    """Group 3: per-value attrition rate measured on the ORIGINAL dataset (smoothed toward its mean).
    No leakage: uses only original labels, never competition train labels."""
    prior = orig[TARGET].mean(); new = []
    cols = CAT_COLS + [c for c in tr.columns
                       if c in orig and c not in CAT_COLS + [ID, TARGET] and orig[c].nunique() <= max_card]
    for c in cols:
        g = orig.groupby(orig[c].astype(str), observed=True)[TARGET].agg(["sum", "count"])
        rate = (g["sum"] + smooth * prior) / (g["count"] + smooth)
        name = f"orig_rate_{c}"
        for d in (tr, te):
            d[name] = d[c].astype(str).map(rate).astype(float).fillna(prior)
        new.append(name)
    return tr, te, new


def add_num_as_cat(tr, te, min_card=11, max_card=100):
    """Group 4: medium-cardinality numerics duplicated as categorical (each exact value may carry signal)."""
    new = []
    for c in tr.columns:
        if c in CAT_COLS + [ID, TARGET] or tr[c].dtype.name == "category":
            continue
        k = tr[c].nunique()
        if min_card <= k <= max_card:
            levels = sorted(pd.concat([tr[c], te[c]]).unique())
            name = f"{c}_cat"
            tr[name] = pd.Categorical(tr[c], categories=levels)
            te[name] = pd.Categorical(te[c], categories=levels)
            new.append(name)
    return tr, te, new
