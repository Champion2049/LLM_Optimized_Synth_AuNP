"""Robustness checks on the verified dataset, each run on its own:

  routes   the same recipes and evaluation under three definitions of the synthesis route
  random   random folds of recipes against folds of whole papers
  leakage  second-tier results without the papers read while the second-tier check was being revised

Usage: python experiments/llm_extraction/robustness.py routes|random|leakage
Each writes its section of exp_robustness_<name>.json.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import curated_models as M  # noqa: E402

NAMES = ["global median", "route median", "Ridge", "Random forest", "XGBoost"]
DEV_IDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "second_tier_check_development_ids.json")

# Each definition maps the rule's routes to coarser ones.
DEFINITIONS = {
    # the four routes of the generator and the transfer test, everything else in one group
    "four routes + other": {"Citrate-NaBH4": "Other", "Borohydride": "Other", "Biogenic": "Other"},
    # borohydride and biogenic reductions left in "other"
    "six groups (borohydride in other)": {"Borohydride": "Other", "Biogenic": "Other"},
    "eight groups (used here)": {},
}


def summary(cv):
    best = max(NAMES[2:], key=lambda n: cv[n]["r2_log"])
    return {"route_median_r2": cv["route median"]["r2_log"], "best_model": best, "best_r2": cv[best]["r2_log"],
            "best_r2_sd": cv[best]["r2_log_sd"], "gain": round(cv[best]["r2_log"] - cv["route median"]["r2_log"], 3),
            "best_within_route_r2": cv[best]["r2_log_within_route"],
            "route_median_within_route_r2": cv["route median"]["r2_log_within_route"], "all": cv}


def routes():
    out = {}
    for name, mp in DEFINITIONS.items():
        d = M.load()
        d["route"] = d.route.replace(mp)
        X = M.features(d, sorted(d.route.unique()))
        out[name] = {"groups": int(d.route.nunique()), "route_counts": d.route.value_counts().to_dict(),
                     **summary(M.grouped_cv(d, X))}
    return out


def random_rows():
    out = {}
    for tag, sel in (("all routes", None), ("defined routes", M.UNDESCRIBED)):
        d = M.load()
        if sel:
            d = d[~d.route.isin(sel)].reset_index(drop=True)
        X = M.features(d, sorted(d.route.unique()))
        reps = {n: [] for n in NAMES}
        for r in range(5):
            P = {n: np.zeros(len(d)) for n in NAMES}
            for tr, te in KFold(5, shuffle=True, random_state=M.SEED + r).split(X):
                M.predict_all(d, X, tr, te, P)
            for n in NAMES:
                reps[n].append(M.metrics(d.size_nm.values, P[n], d.route.values))
        cv = {n: {k: round(float(np.mean([m[k] for m in ms])), 3) for k in ("r2_log", "r2_log_within_route")}
              | {"r2_log_sd": round(float(np.std([m["r2_log"] for m in ms])), 3)} for n, ms in reps.items()}
        out[tag] = summary(cv)
    return out


def leakage():
    dev = {i.split("|")[1] for ids in json.load(open(DEV_IDS)).values() for i in ids}
    d = M.load(("main", "second"))
    drop = d.tier.eq("second") & d.key.isin(dev)
    e = d[~drop].reset_index(drop=True)
    out = {"development_papers": len(dev), "recipes_removed": int(drop.sum()), "papers_removed": int(d.doi[drop].nunique()),
           "main_tier_papers_among_them": int(d[d.tier.eq("main") & d.key.isin(dev)].doi.nunique())}
    for tag, x in (("all second-tier papers", d), ("without development papers", e)):
        rt = sorted(x.route.unique())
        ct = M.cross_tier(x, rt)
        out[tag] = {"n_recipes": len(x), "pooled": summary(M.grouped_cv(x, M.features(x, rt))),
                    "main_to_second": {n: ct[n]["r2_log"] for n in NAMES}}
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    res = {"routes": routes, "random": random_rows, "leakage": leakage}[what]()
    json.dump(res, open(f"exp_robustness_{what}.json", "w"), indent=1)
    print(json.dumps({k: ({a: b for a, b in v.items() if a not in ("all",)} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1)[:3500])
