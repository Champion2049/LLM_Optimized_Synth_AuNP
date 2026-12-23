"""Size models on the LLM-extracted, evidence-verified syntheses.

Input: experiments/llm_extraction/syntheses_verified.csv (built by verify_extractions.py).
Unlike the automatic corpus extraction, each row here is one described recipe linked to the
size measured for that recipe, so the label noise that capped the earlier models should drop.

Same evaluation as experiments/real_data_model.py: repeated 5-fold CV grouped by paper (one
paper can contribute several recipes, so papers never straddle folds), plus a time split.
Also reports the noise floor: the spread of sizes among recipes of the standard Turkevich
formulation (citrate:Au 3-5 at ~100 C), compared with the same quantity in the automatic set.

The headline numbers use the main tier only (Claude Sonnet extractions). Two checks use the second tier
(Qwen3-32B extractions of papers the main extraction did not reach, filtered by a second-pass check; see
verify_extractions.py): the same evaluation on both tiers pooled, and models trained on the main-tier
papers and tested on the second-tier papers. (Two samples of second-tier papers were read while that check was
being written; robustness.py leakage repeats the evaluation without them.)

The independent parts run in parallel processes (about four minutes on 22 cores).

Usage: python experiments/llm_extraction/curated_models.py   (writes exp_curated_model_results.json)
"""

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import mannwhitneyu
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
JOBS = 3  # threads per model fit; main() runs several parts at once
DATA = "experiments/llm_extraction/syntheses_verified.csv"
CORPUS = "experiments/real_aunp_dataset.csv"
SYNTH_INDEX = "experiments/synthesis_index.csv"
OUT = "exp_curated_model_results.json"
DETAILS = "experiments/llm_extraction/synthesis_details_verified.csv"
RATIOS = ["citrate", "nabh4", "ascorbic", "ctab", "agno3", "tannic"]
# Routes whose recipes the features can describe. "Other" collects reductions by agents outside the reagent
# features (oxalic acid, pectin, amines, ...), and "Biogenic" reductions by plant or microbial preparations,
# whose active chemistry no recipe states; for both, the inputs are mostly blank.
UNDESCRIBED = ("Other", "Biogenic")


def load(tiers=("main",)):
    d = pd.read_csv(DATA)
    if "tier" in d:
        d = d[d.tier.isin(tiers)]
    # Routes come from the fixed reagent rule in verify_extractions.py, so grouping and the
    # route baseline do not depend on which language model labelled the synthesis.
    if "route_rule" in d:
        d["route_llm"], d["route"] = d.route, d.route_rule
    d = d[(d.source == "described") & d.tem_diameter_nm.notna() & (d["shape"].fillna("sphere") == "sphere")]
    d = d[~d.no_gold_source.astype(bool)]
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


def seeded_growth_size(d):
    """Size expected from mass balance in seeded growth: if the gold added grows the seeds without new
    nucleation, d = d_seed * (1 + Au_added / Au_in_seeds)^(1/3). Au_in_seeds is the gold in the portion of
    seed suspension actually added (seed batch gold x volume added / batch volume), and a growth step repeated
    n times adds n times its gold. Needs the procedure details; NaN where any input is missing."""
    batch_vol = d.get("seed_solution_volume_mL", pd.Series(np.nan, index=d.index)).fillna(
        d.get("seed_total_volume_ml", pd.Series(np.nan, index=d.index)))
    frac = (d.get("seed_volume_added_mL", pd.Series(np.nan, index=d.index)) / batch_vol).clip(upper=1)
    au_seeds = d.get("seed_au_mmol", pd.Series(np.nan, index=d.index)) * frac
    added = d.au_mmol * d.get("growth_repeats", pd.Series(np.nan, index=d.index)).fillna(1)
    return d.get("seed_diameter_nm", pd.Series(np.nan, index=d.index)) * (1 + added / au_seeds) ** (1 / 3)


def add_details(d):
    """Join the verified procedure details (verify_details.py) to the recipes by paper key and synthesis id."""
    if not os.path.exists(DETAILS) or "key" not in d:
        return d, False
    det = pd.read_csv(DETAILS, dtype={"key": str, "id": str})
    d = d.assign(id=d.id.astype(str)).merge(det, on=["key", "id"], how="left", suffixes=("", "_detail"))
    d["ph"] = d.ph.fillna(d.pop("pH")) if "pH" in d else d.ph
    return d, True


DETAIL_ONEHOT = {
    "addition_order": ["gold_into_reductant", "reductant_into_gold", "premixed_then_heated", "seeds_into_growth_solution"],
    "addition_speed": ["rapid", "dropwise", "controlled_rate"],
    "heating_method": ["hotplate", "oil_bath", "water_bath", "heating_mantle", "microwave", "room_temperature"],
}
STIRRING = {"none": 0, "gentle": 1, "moderate": 2, "vigorous": 3}


def detail_features(d, X):
    """The base features plus the procedure details. A detail that a recipe does not state is missing (NaN),
    not 'no', since papers rarely say what they did not do."""
    X = X.copy()
    for col, cats in DETAIL_ONEHOT.items():
        known = d[col].notna()
        for c in cats:
            X[f"{col}={c}"] = np.where(known, (d[col] == c).astype(float), np.nan)
    X["reflux"] = np.where(d.reflux.astype(str).str.lower() == "true", 1.0, np.nan)
    X["aqua_regia_cleaned"] = np.where(d.glassware_aqua_regia.astype(str).str.lower() == "true", 1.0, np.nan)
    X["log_stirring_rpm"] = np.log10(pd.to_numeric(d.stirring_rpm, errors="coerce").clip(lower=10))
    X["stirring_level"] = d.stirring.map(STIRRING)
    X["log_seeded_growth_size"] = np.log10(seeded_growth_size(d))
    return X


def details_ablation(d, routes):
    """Paper-grouped CV with and without the procedure details, on all routes and within the two routes the
    details are aimed at, plus the seeded-growth mass balance on its own."""
    Xb = features(d, routes)
    Xd = detail_features(d, Xb)
    out = {"coverage": {c: round(float(Xd[c].notna().mean()), 3) for c in Xd.columns if c not in Xb.columns}}
    for name, mask in (("all defined routes", np.ones(len(d), bool)), ("Turkevich", d.route.eq("Turkevich").values),
                       ("Seed-Mediated (spheres)", d.route.eq("Seed-Mediated (spheres)").values)):
        sub = d[mask].reset_index(drop=True)
        if sub.doi.nunique() < 25:
            out[name] = {"skipped": f"only {sub.doi.nunique()} papers"}
            continue
        # Control: the same detail columns shuffled across recipes. Extra noisy inputs cost a little skill by
        # themselves, so the details help only if they beat their shuffled copy.
        Xs = Xd.copy()
        new = [c for c in Xd.columns if c not in Xb.columns]
        Xs[new] = Xd[new].sample(frac=1, random_state=SEED).values
        res = {}
        for tag, X in (("base", Xb), ("with details", Xd), ("details shuffled", Xs)):
            cv = grouped_cv(sub, X[mask].reset_index(drop=True), repeats=5)
            res[tag] = {n: {k: cv[n][k] for k in ("r2_log", "r2_log_sd", "r2_log_within_route", "median_abs_pct_error")}
                        for n in ("route median", "Ridge", "Random forest", "XGBoost")}
        out[name] = res
    law = seeded_growth_size(d)
    ok = law.notna() & np.isfinite(law) & (law > 0)
    if ok.sum() >= 10:
        y, p = np.log(d.size_nm[ok]), np.log(law[ok])
        from scipy.stats import spearmanr
        out["seeded_growth_mass_balance"] = {
            "n": int(ok.sum()), "papers": int(d.doi[ok].nunique()),
            "r2_log": round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3),
            "spearman": round(float(spearmanr(y, p)[0]), 3),
            "median_abs_pct_error": round(float(100 * np.median(np.abs(law[ok] / d.size_nm[ok] - 1))), 1)}
    return out


def models():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                       RandomForestRegressor(n_estimators=500, min_samples_leaf=3,
                                                             max_features=0.5, random_state=SEED, n_jobs=JOBS)),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=3, reg_lambda=5.0,
                                random_state=SEED, n_jobs=JOBS),
    }


def predict_all(d, X, tr, te, P, only=None):
    ytr = np.log(d.size_nm.values[tr])
    P["global median"][te] = np.exp(np.median(ytr))
    med = pd.Series(ytr).groupby(d.route.values[tr]).median()
    P["route median"][te] = np.exp(d.route.iloc[te].map(med).fillna(np.median(ytr)).values)
    # Predictions are clipped to the training range of log size: sparse features (pH, seed size)
    # can put a held-out paper many SDs out after scaling, and a linear model then extrapolates
    # to impossible sizes. Trees are bounded already, so this only affects Ridge.
    for n, m in models().items():
        if only and n not in only:
            continue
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
    # One rule for every dataset: split at its median publication year, and report the year.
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


def learning_curve(d, X, fractions=(0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0), repeats=10):
    """Grouped-CV R^2 when only a fraction of the papers is available. A curve still rising at
    1.0 says more papers would help; a flat one says the ceiling is in the data, not its size."""
    papers = d.doi.unique()
    out = {}
    for f in fractions:
        scores = {"route median": [], "XGBoost": [], "within_XGBoost": []}
        for r in range(repeats):
            rng = np.random.default_rng(SEED + 100 * r)
            keep = set(rng.choice(papers, size=max(10, int(f * len(papers))), replace=False))
            sub = d[d.doi.isin(keep)].reset_index(drop=True)
            Xs = X.loc[d.doi.isin(keep)].reset_index(drop=True)
            gid = pd.Series(rng.permutation(sub.doi.nunique()), index=sub.doi.unique())[sub.doi].values
            P = {n: np.zeros(len(sub)) for n in ["global median", "route median", "Ridge", "Random forest", "XGBoost"]}
            for tr, te in GroupKFold(n_splits=5).split(Xs, groups=gid):
                predict_all(sub, Xs, tr, te, P, only=("XGBoost",))
            m_rt = metrics(sub.size_nm.values, P["route median"], sub.route.values)
            m_xg = metrics(sub.size_nm.values, P["XGBoost"], sub.route.values)
            scores["route median"].append(m_rt["r2_log"])
            scores["XGBoost"].append(m_xg["r2_log"])
            scores["within_XGBoost"].append(m_xg.get("r2_log_within_route", np.nan))
        out[str(f)] = {"papers": int(max(10, int(f * len(papers)))),
                       **{k: round(float(np.nanmean(v)), 3) for k, v in scores.items()},
                       **{k + "_sd": round(float(np.nanstd(v)), 3) for k, v in scores.items()}}
    return out


def turkevich_frens(d):
    """Within the Turkevich route alone: does size fall with the citrate-to-gold ratio, and can
    a model using only that ratio, temperature and time beat the route median on held-out papers?"""
    from scipy.stats import spearmanr
    t = d[(d.route == "Turkevich") & d.citrate_to_au.gt(0)].reset_index(drop=True)
    if len(t) < 30:
        return {"skipped": f"only {len(t)} Turkevich recipes with a citrate ratio"}
    rho, p = spearmanr(t.citrate_to_au, t.size_nm)
    X = pd.DataFrame({"log_citrate_to_au": np.log(t.citrate_to_au), "temperature_c": t.temperature_c,
                      "log_time_min": np.log10(t.time_min.clip(lower=0.1)),
                      "log_au_conc_mm": np.log10(t.au_conc_mm.clip(lower=1e-4))})
    y = np.log(t.size_nm.values)
    pred_med, pred_rf = np.zeros(len(t)), np.zeros(len(t))
    gid = pd.Series(np.random.default_rng(SEED).permutation(t.doi.nunique()), index=t.doi.unique())[t.doi].values
    rf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                       RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=JOBS))
    for tr, te in GroupKFold(n_splits=5).split(X, groups=gid):
        pred_med[te] = np.median(y[tr])
        pred_rf[te] = rf.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    r2 = lambda p_: 1 - np.sum((y - p_) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"n_recipes": int(len(t)), "n_papers": int(t.doi.nunique()),
            "spearman_size_vs_citrate_ratio": round(float(rho), 3), "p": float(f"{p:.2g}"),
            "grouped_r2_median": round(float(r2(pred_med)), 3),
            "grouped_r2_random_forest": round(float(r2(pred_rf)), 3)}


def noise_floor(sizes):
    s = np.asarray(sizes, float)
    if len(s) < 5:
        return None
    return {"n": int(len(s)), "median_nm": round(float(np.median(s)), 1),
            "p10_p90_nm": [round(float(np.quantile(s, .1)), 1), round(float(np.quantile(s, .9)), 1)],
            "log_sd": round(float(np.std(np.log(s))), 3)}


def cross_tier(d, routes):
    """Train on the main-tier papers, predict the second-tier papers."""
    X = features(d, routes)
    tr = np.where(d.tier.values == "main")[0]
    te = np.where(d.tier.values == "second")[0]
    names = ["global median", "route median", "Ridge", "Random forest", "XGBoost"]
    P = {n: np.zeros(len(d)) for n in names}
    predict_all(d, X, tr, te, P)
    return {"train_recipes": int(len(tr)), "train_papers": int(d.doi.iloc[tr].nunique()),
            "test_recipes": int(len(te)), "test_papers": int(d.doi.iloc[te].nunique()),
            **{n: metrics(d.size_nm.values[te], P[n][te], d.route.values[te]) for n in names}}


def dataset(name):
    d = load(("main", "second") if name in ("both", "second") else ("main",))
    if name == "defined":
        d = d[~d.route.isin(UNDESCRIBED)]
    if name == "second":
        d = d[d.tier.eq("second")]
    d = d.reset_index(drop=True)
    return d, features(d, sorted(d.route.unique()))


def details_part(tiers):
    """Procedure details (second extraction pass), when present: do they add skill on held-out papers?"""
    dd, have = add_details(load(tiers))
    if not have:
        return None
    dd = dd[~dd.route.isin(UNDESCRIBED)].reset_index(drop=True)
    out = details_ablation(dd, sorted(dd.route.unique()))
    # Chemistry check on the labels themselves: reversed Turkevich (gold into hot citrate) should give
    # smaller particles than the standard order.
    t = dd[dd.route == "Turkevich"]
    x = t[t.addition_order == "reductant_into_gold"].size_nm.dropna()
    y = t[t.addition_order == "gold_into_reductant"].size_nm.dropna()
    out["turkevich_addition_order"] = {
        "standard_n": len(x), "standard_median_nm": round(float(x.median()), 1),
        "reversed_n": len(y), "reversed_median_nm": round(float(y.median()), 1),
        "mann_whitney_p": float(mannwhitneyu(x, y).pvalue)}
    return out


def part(task):
    """One independent piece of the analysis: (kind, dataset)."""
    kind, name = task
    if kind == "details":
        return details_part(("main",) if name == "main" else ("main", "second"))
    d, X = dataset(name)
    if kind == "cv":
        return grouped_cv(d, X)
    if kind == "curve":
        return learning_curve(d, X)
    if kind == "time":
        # A subset keeps the cutoff of the dataset it is drawn from, so both use the same training period.
        return time_split(d, X, int(np.nanmedian(load().year)) if name == "defined" else None)
    if kind == "citrate":
        return turkevich_frens(d)
    return cross_tier(d, sorted(d.route.unique()))


def main():
    d, X = dataset("main")
    dr, Xd = dataset("defined")
    std_curated = d[(d.route == "Turkevich") & d.citrate_to_au.between(3, 5) & d.temperature_c.between(95, 105)]
    auto = pd.read_csv(CORPUS)
    std_auto = auto[(auto.route == "Turkevich") & auto.citrate_to_au.between(3, 5) & auto.temperature_c.between(95, 105)]
    second = load(("main", "second")).tier.eq("second").any()
    tasks = [("details", "main"), ("details", "both"), ("cv", "main"), ("cv", "defined"), ("curve", "main"),
             ("curve", "defined"), ("time", "main"), ("time", "defined"), ("citrate", "main")]
    if second:
        tasks += [("cv", "both"), ("cv", "second"), ("curve", "both"), ("time", "both"), ("citrate", "both"), ("cross", "both")]
    with ProcessPoolExecutor(max_workers=7) as ex:
        r = dict(zip(tasks, ex.map(part, tasks)))
    res = {
        "n_recipes": int(len(d)), "n_papers": int(d.doi.nunique()),
        "route_counts": d.route.value_counts().to_dict(),
        "feature_coverage": X.notna().mean().round(2).to_dict(),
        "grouped_cv_5x5": r["cv", "main"], "time_split_median_year": r["time", "main"],
        "noise_floor_standard_turkevich": {"curated": noise_floor(std_curated.size_nm),
                                           "automatic": noise_floor(std_auto.size_nm.dropna())},
        "learning_curve": r["curve", "main"], "turkevich_citrate_ratio": r["citrate", "main"],
        "defined_routes": {
            "excluded_routes": list(UNDESCRIBED), "n_recipes": int(len(dr)), "n_papers": int(dr.doi.nunique()),
            "route_counts": dr.route.value_counts().to_dict(),
            "feature_coverage": Xd.notna().mean().round(2).to_dict(),
            "grouped_cv_5x5": r["cv", "defined"], "time_split_median_year": r["time", "defined"],
            "learning_curve": r["curve", "defined"]},
    }
    for tag, name in (("details_main", "main"), ("details_both_tiers", "both")):
        if r["details", name]:
            res[tag] = r["details", name]
    if second:
        both, _ = dataset("both")
        is2 = both.tier.eq("second")
        res["with_second_tier"] = {
            "n_recipes": int(len(both)), "n_papers": int(both.doi.nunique()),
            "second_tier_recipes": int(is2.sum()), "second_tier_papers": int(both.doi[is2].nunique()),
            "route_counts": both.route.value_counts().to_dict(),
            "grouped_cv_5x5": r["cv", "both"], "time_split_median_year": r["time", "both"],
            "learning_curve": r["curve", "both"], "turkevich_citrate_ratio": r["citrate", "both"],
            "train_main_test_second": r["cross", "both"],
            "second_tier_feature_coverage": dataset("second")[1].notna().mean().round(2).to_dict(),
            "second_tier_only_grouped_cv_5x5": r["cv", "second"]}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
