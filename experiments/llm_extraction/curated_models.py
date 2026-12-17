"""Size models on the LLM-extracted, evidence-verified syntheses.

Input: experiments/llm_extraction/syntheses_verified.csv (built by verify_extractions.py).
Unlike the automatic corpus extraction, each row here is one described recipe linked to the
size measured for that recipe, so the label noise that capped the earlier models should drop.

Same evaluation as experiments/real_data_model.py: repeated 5-fold CV grouped by paper (one
paper can contribute several recipes, so papers never straddle folds), plus a time split.
Also reports the noise floor: the spread of sizes among recipes of the standard Turkevich
formulation (citrate:Au 3-5 at ~100 C), compared with the same quantity in the automatic set.

Usage: python experiments/llm_extraction/curated_models.py   (writes exp_curated_model_results.json)
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from real_data_model import metrics  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
DATA = "experiments/llm_extraction/syntheses_verified.csv"
CORPUS = "experiments/real_aunp_dataset.csv"
SYNTH_INDEX = "experiments/synthesis_index.csv"
OUT = "exp_curated_model_results.json"
RATIOS = ["citrate", "nabh4", "ascorbic", "ctab", "agno3", "tannic"]


def load():
    d = pd.read_csv(DATA)
    d = d[(d.source == "described") & d.tem_diameter_nm.notna() & (d["shape"].fillna("sphere") == "sphere")]
    d = d[d.route.ne("Seed-Mediated (CTAB rods)") & d.tem_diameter_nm.between(1, 300)].copy()
    # Publication years come from whichever index the paper was drawn from: the text-mined
    # corpus for the first curated set, the Europe PMC search index for the wider one.
    frames = [pd.read_csv(CORPUS)[["doi", "year"]]]
    if os.path.exists(SYNTH_INDEX):
        frames.append(pd.read_csv(SYNTH_INDEX)[["doi", "year"]])
    years = pd.concat(frames).dropna(subset=["doi"]).drop_duplicates("doi")
    d = d.merge(years, on="doi", how="left").reset_index(drop=True)
    d = d.rename(columns={"tem_diameter_nm": "size_nm"})
    return d


def features(d, routes):
    X = pd.DataFrame(index=d.index)
    for r in routes:
        X["route=" + r] = (d.route == r).astype(float)
    X["temperature_c"] = d.temperature_c
    X["log_time_min"] = np.log10(d.time_min.clip(lower=0.1))
    X["ph"] = d.ph
    for k in RATIOS:
        X[f"log1p_{k}_to_au"] = np.log1p(d[f"{k}_to_au"].clip(lower=0, upper=1e4))
    X["log_au_conc_mm"] = np.log10(d.au_conc_mm.clip(lower=1e-4))
    X["log_seed_diameter"] = np.log10(d.get("seed_diameter_nm", pd.Series(np.nan, index=d.index)))
    au_per_seed = d.au_mmol / d.get("seed_au_mmol", pd.Series(np.nan, index=d.index))
    X["log_au_per_seed_au"] = np.log10(au_per_seed.clip(lower=1e-3))
    return X


def models():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                       RandomForestRegressor(n_estimators=500, min_samples_leaf=3,
                                                             max_features=0.5, random_state=SEED, n_jobs=-1)),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=3, reg_lambda=5.0,
                                random_state=SEED, n_jobs=8),
    }


def predict_all(d, X, tr, te, P):
    ytr = np.log(d.size_nm.values[tr])
    P["global median"][te] = np.exp(np.median(ytr))
    med = pd.Series(ytr).groupby(d.route.values[tr]).median()
    P["route median"][te] = np.exp(d.route.iloc[te].map(med).fillna(np.median(ytr)).values)
    # Predictions are clipped to the training range of log size: sparse features (pH, seed size)
    # can put a held-out paper many SDs out after scaling, and a linear model then extrapolates
    # to impossible sizes. Trees are bounded already, so this only affects Ridge.
    for n, m in models().items():
        pred = m.fit(X.iloc[tr], ytr).predict(X.iloc[te])
        P[n][te] = np.exp(np.clip(pred, ytr.min(), ytr.max()))


def grouped_cv(d, X, repeats=5):
    names = ["global median", "route median", "Ridge", "Random forest", "XGBoost"]
    papers = d.doi.unique()
    reps = {n: [] for n in names}
    for r in range(repeats):
        perm = np.random.default_rng(SEED + r).permutation(len(papers))
        gid = pd.Series(perm, index=papers)[d.doi].values
        P = {n: np.zeros(len(d)) for n in names}
        for tr, te in GroupKFold(n_splits=5).split(X, groups=gid):
            predict_all(d, X, tr, te, P)
        for n in names:
            reps[n].append(metrics(d.size_nm.values, P[n], d.route.values))
    out = {}
    for n, ms in reps.items():
        out[n] = {k: (round(float(np.mean([m[k] for m in ms])), 3) if k != "n" else ms[0]["n"]) for k in ms[0]}
        out[n]["r2_log_sd"] = round(float(np.std([m["r2_log"] for m in ms])), 3)
    return out


def time_split(d, X, cutoff=None):
    # The curated corpus skews recent, so a fixed 2015 cutoff leaves too little to train on.
    # Split at the median year instead and report which year that was.
    if cutoff is None:
        cutoff = int(np.nanmedian(d.year))
    tr = np.where(d.year <= cutoff)[0]
    te = np.where(d.year > cutoff)[0]
    if len(te) < 20 or len(tr) < 50:
        return {"skipped": f"too few records (train {len(tr)}, test {len(te)}) at cutoff {cutoff}"}
    names = ["global median", "route median", "Ridge", "Random forest", "XGBoost"]
    P = {n: np.zeros(len(d)) for n in names}
    predict_all(d, X, tr, te, P)
    return {"cutoff_year": int(cutoff), "train_n": int(len(tr)), "test_n": int(len(te)),
            **{n: metrics(d.size_nm.values[te], P[n][te], d.route.values[te]) for n in names}}


def noise_floor(sizes):
    s = np.asarray(sizes, float)
    if len(s) < 5:
        return None
    return {"n": int(len(s)), "median_nm": round(float(np.median(s)), 1),
            "p10_p90_nm": [round(float(np.quantile(s, .1)), 1), round(float(np.quantile(s, .9)), 1)],
            "log_sd": round(float(np.std(np.log(s))), 3)}


def main():
    d = load()
    routes = sorted(d.route.unique())
    X = features(d, routes)
    std_curated = d[(d.route == "Turkevich") & d.citrate_to_au.between(3, 5) & d.temperature_c.between(95, 105)]
    auto = pd.read_csv(CORPUS)
    std_auto = auto[(auto.route == "Turkevich") & auto.citrate_to_au.between(3, 5) & auto.temperature_c.between(95, 105)]
    res = {
        "n_recipes": int(len(d)), "n_papers": int(d.doi.nunique()),
        "route_counts": d.route.value_counts().to_dict(),
        "feature_coverage": X.notna().mean().round(2).to_dict(),
        "grouped_cv_5x5": grouped_cv(d, X),
        "time_split_median_year": time_split(d, X),
        "noise_floor_standard_turkevich": {"curated": noise_floor(std_curated.size_nm),
                                           "automatic": noise_floor(std_auto.size_nm.dropna())},
    }
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
