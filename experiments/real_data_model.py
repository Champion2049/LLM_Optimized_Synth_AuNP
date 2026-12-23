"""Train and evaluate particle-size models on real, literature-extracted syntheses.

Input: experiments/real_aunp_dataset.csv (built by build_real_dataset.py), one row per paper.
Task: predict the reported TEM diameter of spherical gold particles from synthesis
conditions a chemist sets before the reaction: route, reagent-to-gold molar ratios, gold
concentration, temperature and time.

Evaluation:
* Repeated 5-fold cross-validation (5 repeats). Each row is a different paper, so no paper
  is ever in both train and test.
* A time split at the median publication year of the dataset, the rule used for every dataset in
  the paper: train on papers up to that year, test on later ones.
Hyperparameters are fixed in advance, not tuned on these folds.

Size is modelled on the log scale, because errors in particle size are proportional (a 5 nm
miss matters at 10 nm and not at 100 nm). Metrics are reported in nm and as proportions.

Usage: python experiments/real_data_model.py
Writes exp_real_model_results.json.
"""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

DATA = "experiments/real_aunp_dataset.csv"
OUT = "exp_real_model_results.json"
SEED = 42
RATIOS = ["citrate", "nabh4", "ascorbic", "ctab", "agno3", "tannic", "naoh"]


def load(path=DATA):
    d = pd.read_csv(path)
    d = d[d.size_nm.notna() & (d.route != "Seed-Mediated (rod)") & (d.dominant_shape == "sphere")]
    d = d[(d.size_nm >= 1) & (d.size_nm <= 300)].reset_index(drop=True)
    return d


def load_recipe_linked(path=DATA):
    """Cleaner label: one distinct sphere diameter stated in the recipe paragraph itself."""
    d = pd.read_csv(path)
    d = d[(d.route != "Seed-Mediated (rod)") & (d.recipe_size_distinct == 1)].copy()
    d["size_nm"] = d.recipe_size_nm
    d = d[(d.size_nm >= 1) & (d.size_nm <= 300)].reset_index(drop=True)
    return d


def features(d, routes):
    X = pd.DataFrame(index=d.index)
    for r in routes:
        X["route=" + r] = (d.route == r).astype(float)
    X["temperature_c"] = d.temperature_c
    X["temperature_inferred"] = d.temperature_source.fillna("").str.startswith("inferred").astype(float)
    X["log_time_min"] = np.log10(d.time_min.clip(lower=0.1))
    for k in RATIOS:
        X[f"log1p_{k}_to_au"] = np.log1p(d[f"{k}_to_au"].clip(lower=0, upper=1e4))
    X["log_au_conc_mm"] = np.log10(d.au_conc_mm.clip(lower=1e-4))
    X["seed_flag"] = d.seed_flag.astype(float)
    return X


def make_models():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                       RandomForestRegressor(n_estimators=500, min_samples_leaf=5,
                                                             max_features=0.5, random_state=SEED, n_jobs=-1)),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0,
                                random_state=SEED, n_jobs=8),
    }


def metrics(y_nm, p_nm, routes):
    y, p = np.log(y_nm), np.log(p_nm)
    ratio = p_nm / y_nm
    sse = np.sum((y - p) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    # within-route: variance left after subtracting each route's mean (log scale)
    df = pd.DataFrame({"y": y, "r": routes})
    sst_w = np.sum((df.y - df.groupby("r").y.transform("mean")) ** 2)
    return {
        "n": int(len(y)),
        "mae_nm": round(float(np.mean(np.abs(y_nm - p_nm))), 2),
        "median_ae_nm": round(float(np.median(np.abs(y_nm - p_nm))), 2),
        "median_abs_pct_error": round(float(np.median(np.abs(ratio - 1)) * 100), 1),
        "within_25pct": round(float(np.mean(np.abs(ratio - 1) <= 0.25)), 3),
        "within_factor_1.5": round(float(np.mean((ratio <= 1.5) & (ratio >= 1 / 1.5))), 3),
        "r2_log": round(float(1 - sse / sst), 3),
        "r2_log_within_route": round(float(1 - sse / sst_w), 3),
        "spearman": round(float(spearmanr(y_nm, p_nm)[0]), 3),
    }


def baseline_predict(kind, tr, te):
    ly = np.log(tr.size_nm)
    if kind == "global median":
        return np.full(len(te), np.exp(ly.median()))
    med = tr.assign(ly=ly).groupby("route").ly.median()
    return np.exp(te.route.map(med).fillna(ly.median()).values)


def evaluate_split(d, X, tr_idx, te_idx, preds):
    tr, te = d.iloc[tr_idx], d.iloc[te_idx]
    for b in ("global median", "route median"):
        preds[b][te_idx] = baseline_predict(b, tr, te)
    ytr = np.log(tr.size_nm.values)
    for name, m in make_models().items():
        m.fit(X.iloc[tr_idx], ytr)
        preds[name][te_idx] = np.exp(m.predict(X.iloc[te_idx]))


def cross_validate(d, X):
    names = ["global median", "route median", "Ridge", "Random forest", "XGBoost"]
    per_repeat = {n: [] for n in names}
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    splits = list(rkf.split(X))
    for rep in range(5):
        preds = {n: np.zeros(len(d)) for n in names}
        for tr_idx, te_idx in splits[rep * 5:(rep + 1) * 5]:
            evaluate_split(d, X, tr_idx, te_idx, preds)
        for n in names:
            per_repeat[n].append(metrics(d.size_nm.values, preds[n], d.route.values))
    out = {}
    for n, ms in per_repeat.items():
        out[n] = {k: (round(float(np.mean([m[k] for m in ms])), 3) if k != "n" else ms[0]["n"]) for k in ms[0]}
        out[n]["r2_log_sd"] = round(float(np.std([m["r2_log"] for m in ms])), 3)
    return out


def time_split(d, X, cutoff=None):
    if cutoff is None:
        cutoff = int(np.nanmedian(d.year))
    tr_idx = np.where(d.year <= cutoff)[0]
    te_idx = np.where(d.year > cutoff)[0]
    names = ["global median", "route median", "Ridge", "Random forest", "XGBoost"]
    preds = {n: np.zeros(len(d)) for n in names}
    evaluate_split(d, X, tr_idx, te_idx, preds)
    te = d.iloc[te_idx]
    return {"cutoff_year": cutoff, "train_n": int(len(tr_idx)), "test_n": int(len(te_idx)),
            **{n: metrics(te.size_nm.values, preds[n][te_idx], te.route.values) for n in names}}


def turkevich_response(d, X):
    """Does the fitted model reproduce the citrate-ratio curve? Vary the ratio on every
    Turkevich paper with all else fixed, and report the median predicted size."""
    m = make_models()["XGBoost"].fit(X, np.log(d.size_nm.values))
    tk = X[d.route.values == "Turkevich"].copy()
    out = {}
    for r in (0.5, 1.0, 2.0, 3.0, 3.88, 5.0, 8.0):
        tk["log1p_citrate_to_au"] = np.log1p(r)
        out[str(r)] = round(float(np.median(np.exp(m.predict(tk)))), 1)
    return out


def main():
    d = load()
    routes = sorted(d.route.unique())
    X = features(d, routes)
    res = {
        "n_papers": int(len(d)),
        "route_counts": d.route.value_counts().to_dict(),
        "cross_validation_5x5": cross_validate(d, X),
        "time_split_median_year": time_split(d, X),
        "turkevich_citrate_response_xgb": turkevich_response(d, X),
    }
    # sensitivity: papers whose reported sizes agree to within a factor of 1.5
    tight = d[(d.size_spread.isna()) | (d.size_spread <= 1.5)].reset_index(drop=True)
    res["cross_validation_tight_size_subset"] = cross_validate(tight, features(tight, routes))
    linked = load_recipe_linked()
    res["recipe_linked_n"] = int(len(linked))
    res["recipe_linked_route_counts"] = linked.route.value_counts().to_dict()
    res["cross_validation_recipe_linked"] = cross_validate(linked, features(linked, routes))
    res["time_split_recipe_linked"] = time_split(linked, features(linked, routes), res["time_split_median_year"]["cutoff_year"])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
