"""Biomedical outcomes from real, published data.

Replaces the generator's invented targeting-efficiency and cytotoxicity rules with models
trained on two published meta-analysis datasets (see experiments/external_data/SOURCES.md):

* Tumour delivery: Nano-Tumor Database 2023 (Chen et al., ACS Nano 2023). One record per
  nanoparticle formulation and tumour model, with tumour %ID over time. Target: log10 of the
  maximum tumour %ID (the delivery efficiency the database reports as DEmax, approximated here
  as the largest measured %ID).
* Cytotoxicity: Labouta et al., ACS Nano 2019. One record per dose and exposure. Target:
  % cell viability, and the ISO 10993-5 call (viability < 70% = cytotoxic).

Both are evaluated with grouped 5-fold cross-validation by source study, so no study is in
both train and test, and results are reported for all particles and for gold particles alone.
Particle descriptors used as inputs (size, zeta potential, shape, coating) are exactly the
properties the synthesis models are meant to predict, which is what lets the two stages chain.

Usage: python experiments/biomedical_real_models.py   (writes exp_biomedical_real_results.json)
"""

import json
import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")
SEED = 42
TUMOR_XLSX = "experiments/external_data/nano_tumor_database_2023.xlsx"
CYTO_XLSX = "experiments/external_data/labouta2019_cytotoxicity.xlsx"
OUT = "exp_biomedical_real_results.json"


# ------------------------------------------------------------------ tumour delivery
def _num(pattern, s):
    m = re.search(pattern, str(s))
    return float(m.group(1)) if m else np.nan


def load_tumor():
    raw = pd.read_excel(TUMOR_XLSX, sheet_name=0).iloc[1:].reset_index(drop=True)
    raw["block"] = pd.to_numeric(raw["No."], errors="coerce")
    valid_start = raw.block.notna() & raw["Targeting Strategy"].isin(["Active", "Passive"])
    raw.loc[~valid_start & raw["No."].notna(), "block"] = np.nan  # reference-list rows
    raw["block"] = raw.block.where(valid_start).ffill()
    props = ["Particle Type", "Core material", "Targeting Strategy", "Shape", "Size", "Zeta Potential",
             "Tumor Cell", "NP Administration (mg/kg)", "Reference"]
    raw[props] = raw.groupby("block")[props].ffill()
    raw = raw[raw.block.notna()]
    raw["t_h"] = pd.to_numeric(raw["Time point (h)"], errors="coerce")
    raw["tumor_id"] = pd.to_numeric(raw["Biodistribution (%ID)"], errors="coerce")
    g = raw.groupby("block")
    d = g[props].first()
    d["de_max"] = g.tumor_id.max()
    d["n_timepoints"] = g.t_h.count()
    d = d[d.de_max > 0].copy()
    d["tem_nm"] = d.Size.map(lambda s: _num(r"TEM:\s*([\d.]+)", s))
    d["hd_nm"] = d.Size.map(lambda s: _num(r"HD:\s*([\d.]+)", s))
    d["size_nm"] = d.tem_nm.fillna(d.hd_nm)
    d["zeta_mv"] = pd.to_numeric(d["Zeta Potential"], errors="coerce")
    d["dose_mgkg"] = d["NP Administration (mg/kg)"].map(lambda s: _num(r";\s*([\d.]+)", s))
    d["orthotopic"] = d["Tumor Cell"].astype(str).str.contains("Orthotopic", case=False).astype(float)
    d["is_gold"] = (d["Core material"] == "Gold").astype(float)
    return d.reset_index(drop=True)


def tumor_features(d):
    X = pd.DataFrame(index=d.index)
    X["log_size"] = np.log10(d.size_nm)
    X["log_hd"] = np.log10(d.hd_nm)
    X["zeta_mv"] = d.zeta_mv
    X["active"] = (d["Targeting Strategy"] == "Active").astype(float)
    X["log_dose"] = np.log10(d.dose_mgkg.clip(lower=1e-3))
    X["orthotopic"] = d.orthotopic
    X["inorganic"] = (d["Particle Type"] == "INM").astype(float)
    for m in ["Gold", "Polymeric", "Liposome", "Silica", "Iron Oxide", "Hydrogel", "Dendrimer"]:
        X["mat=" + m] = (d["Core material"] == m).astype(float)
    for s in ["Spherical", "Rod", "Plate", "Others"]:
        X["shape=" + s] = d.Shape.astype(str).str.contains(s, case=False).astype(float)
    return X.fillna(X.median())


def eval_reg(y, p, mask=None):
    if mask is not None:
        y, p = y[mask], p[mask]
    return {"n": int(len(y)), "r2": round(float(r2_score(y, p)), 3),
            "spearman": round(float(spearmanr(y, p)[0]), 3),
            "mae": round(float(np.mean(np.abs(y - p))), 3)}


def tumor_experiment():
    d = load_tumor()
    X, y = tumor_features(d), np.log10(d.de_max.values)
    groups = d.Reference.astype(str).values
    gkf = GroupKFold(n_splits=5)
    P = {k: np.zeros(len(d)) for k in ("global median", "material median", "random forest")}
    for tr, te in gkf.split(X, y, groups):
        P["global median"][te] = np.median(y[tr])
        med = pd.Series(y[tr]).groupby(d["Core material"].values[tr]).median()
        P["material median"][te] = d["Core material"].iloc[te].map(med).fillna(np.median(y[tr])).values
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5, random_state=SEED, n_jobs=-1)
        P["random forest"][te] = rf.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    gold = d.is_gold.values == 1
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5, random_state=SEED, n_jobs=-1).fit(X, y)
    imp = sorted(zip(X.columns, rf.feature_importances_), key=lambda t: -t[1])[:8]
    return {
        "n_formulations": int(len(d)), "n_studies": int(d.Reference.nunique()),
        "n_gold": int(gold.sum()), "n_gold_studies": int(d[gold].Reference.nunique()),
        "median_de_max_pct_id": {"all": round(float(d.de_max.median()), 2), "gold": round(float(d[gold].de_max.median()), 2)},
        "grouped_cv_all": {k: eval_reg(y, p) for k, p in P.items()},
        "grouped_cv_gold_only_rows": {k: eval_reg(y, p, gold) for k, p in P.items()},
        "feature_importance": {k: round(float(v), 3) for k, v in imp},
        "gold_size_vs_delivery_spearman": round(float(spearmanr(d[gold].size_nm, d[gold].de_max, nan_policy="omit")[0]), 3),
    }


# ------------------------------------------------------------------ cytotoxicity
def load_cyto():
    c = pd.read_excel(CYTO_XLSX, sheet_name=0)
    c.columns = [str(x).strip() for x in c.columns]
    c = c.rename(columns={"Concentration μM": "conc_um", "% Cell viability": "viability",
                          "Diameter (nm)": "diameter_nm", "Zeta potential (mV)": "zeta_mv",
                          "Exposure time (h)": "exposure_h", "Reference DOI": "ref"})
    for k in ("conc_um", "viability", "diameter_nm", "zeta_mv", "exposure_h"):
        c[k] = pd.to_numeric(c[k], errors="coerce")
    c = c[c.viability.notna() & c.conc_um.notna()].reset_index(drop=True)
    return c


def cyto_features(c):
    X = pd.DataFrame(index=c.index)
    X["log_conc"] = np.log10(c.conc_um.clip(lower=1e-9))
    X["log_diameter"] = np.log10(c.diameter_nm)
    X["zeta_mv"] = c.zeta_mv
    X["log_exposure"] = np.log10(c.exposure_h.clip(lower=0.1))
    X["coated"] = c.coat.notna().astype(float)
    X["primary_cells"] = (c["Cell line (L)/primary cells (P)"] == "P").astype(float)
    X["human"] = (c["Human(H)/Animal(A) cells"] == "H").astype(float)
    for m in c.Nanoparticle.value_counts().index[:12]:
        X["np=" + m] = (c.Nanoparticle == m).astype(float)
    for m in c["Biochemical metric"].value_counts().index[:6]:
        X["metric=" + m] = (c["Biochemical metric"] == m).astype(float)
    for m in c["Cell morphology"].value_counts().index[:6]:
        X["cell=" + m] = (c["Cell morphology"] == m).astype(float)
    return X.fillna(X.median())


def cyto_experiment():
    c = load_cyto()
    X, y = cyto_features(c), c.viability.values
    yb = (y < 70).astype(int)
    groups = c.ref.astype(str).values
    gkf = GroupKFold(n_splits=5)
    P = {k: np.zeros(len(c)) for k in ("global median", "material median", "random forest")}
    PB = np.zeros(len(c))
    for tr, te in gkf.split(X, y, groups):
        P["global median"][te] = np.median(y[tr])
        med = pd.Series(y[tr]).groupby(c.Nanoparticle.values[tr]).median()
        P["material median"][te] = c.Nanoparticle.iloc[te].map(med).fillna(np.median(y[tr])).values
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=-1)
        P["random forest"][te] = rf.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        cl = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features=0.5, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        PB[te] = cl.fit(X.iloc[tr], yb[tr]).predict_proba(X.iloc[te])[:, 1]
    gold = (c.Nanoparticle == "Au").values

    def cls(mask):
        return {"n": int(mask.sum()), "toxic_rate": round(float(yb[mask].mean()), 3),
                "auc": round(float(roc_auc_score(yb[mask], PB[mask])), 3) if len(set(yb[mask])) > 1 else None,
                "f1_at_0.5": round(float(f1_score(yb[mask], PB[mask] >= 0.5)), 3)}

    all_mask = np.ones(len(c), bool)
    return {
        "n_measurements": int(len(c)), "n_studies": int(c.ref.nunique()),
        "n_gold": int(gold.sum()), "n_gold_studies": int(c[gold].ref.nunique()),
        "grouped_cv_viability_all": {k: eval_reg(y, p) for k, p in P.items()},
        "grouped_cv_viability_gold_rows": {k: eval_reg(y, p, gold) for k, p in P.items()},
        "grouped_cv_iso_cytotoxic_all": cls(all_mask),
        "grouped_cv_iso_cytotoxic_gold": cls(gold),
    }


def random_vs_grouped(X, y, groups, classifier=False):
    """Same model, two splits: shuffled 5-fold (studies leak across folds) vs grouped by study."""
    out = {}
    for name, splitter in (("random split", KFold(5, shuffle=True, random_state=SEED)),
                           ("grouped by study", GroupKFold(n_splits=5))):
        p = np.zeros(len(y))
        for tr, te in splitter.split(X, y, groups):
            if classifier:
                m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features=0.5,
                                           class_weight="balanced", random_state=SEED, n_jobs=-1)
                p[te] = m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            else:
                m = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
                                          random_state=SEED, n_jobs=-1)
                p[te] = m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        out[name] = ({"auc": round(float(roc_auc_score(y, p)), 3)} if classifier else eval_reg(y, p))
    return out


def main():
    res = {"tumor_delivery": tumor_experiment(), "cytotoxicity": cyto_experiment()}
    d = load_tumor()
    res["tumor_delivery"]["leakage_check_rf"] = random_vs_grouped(
        tumor_features(d), np.log10(d.de_max.values), d.Reference.astype(str).values)
    c = load_cyto()
    res["cytotoxicity"]["leakage_check_rf_viability"] = random_vs_grouped(
        cyto_features(c), c.viability.values, c.ref.astype(str).values)
    res["cytotoxicity"]["leakage_check_rf_iso_class"] = random_vs_grouped(
        cyto_features(c), (c.viability.values < 70).astype(int), c.ref.astype(str).values, classifier=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
