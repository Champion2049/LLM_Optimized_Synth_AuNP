"""Analyse the verified gold-nanoparticle drug-loading dataset.

Input: drug_loading_dataset.csv (from verify_drug_loading.py).

Steps
  1. Classify the cargo (small molecule / nucleic acid / protein or peptide / radionuclide) and keep
     gold-containing carriers (core_material gold, gold-silica or gold-polymer hybrid).
  2. Describe the data per paper, not per row: a few papers contribute a whole table of
     conditions, so every summary is a median of per-paper medians.
  3. Ask whether loading can be predicted across papers. Target: loading efficiency (%) and
     loading content (%) separately (they are different quantities). Features: cargo class,
     doxorubicin flag, shape, core and hydrodynamic size, zeta, attachment and coating class.
     Evaluation: GroupKFold by paper, 5 folds x 5 repeats, against the global and the
     per-attachment median.
  4. Compare with a random row split, to show how much within-paper rows inflate the score.

Writes exp_drug_loading_results.json at the repo root.
Usage: python experiments/llm_extraction/drug_loading_analysis.py
"""

import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "..", "exp_drug_loading_results.json")
SEED = 42

NUCLEIC = re.compile(r"rna|dna|oligo|plasmid|aptamer|antisense|mir-?\d|crispr", re.I)
PROTEIN = re.compile(r"albumin|ovalbumin|insulin|antibod|mab\b|trastuzumab|il-?2|peptide|protein|enzyme|"
                     r"interleukin|antigen|cytochrome|lysozyme", re.I)
RADIO = re.compile(r"\d{2,3}\s*[a-z]{1,2}\b|^[a-z]{1,2}-?\d{2,3}$|radio|astatine|iodine-|lutetium|"
                   r"technetium|\b(?:211at|177lu|99mtc|125i|131i|64cu)\b", re.I)
GOLD_CORES = {"gold", "gold-silica", "gold-polymer hybrid"}


def cargo_class(drug):
    d = str(drug or "")
    if NUCLEIC.search(d):
        return "nucleic acid"
    if RADIO.search(d) and not re.search(r"fluorouracil|5-fu", d, re.I):
        return "radionuclide"
    if PROTEIN.search(d):
        return "protein/peptide"
    return "small molecule"


def coating_class(c):
    c = str(c or "").lower()
    for key, rx in [("PEG", r"peg"), ("chitosan", r"chitosan"), ("citrate", r"citrate"),
                    ("lipid", r"lipid|liposom|phospholip"), ("silica", r"silica|sio2"),
                    ("polymer", r"poly|plga|pla\b|pcl|hyaluron|dextran|alginate|gelatin"),
                    ("thiol ligand", r"thiol|sh\b|cysteam|mercapto")]:
        if re.search(rx, c):
            return key
    return "other/none" if c not in ("", "nan", "none") else "not stated"


def attachment_class(a):
    a = str(a or "").lower()
    if "covalent" in a or "thiol" in a:
        return "covalent/thiol"
    if "encapsul" in a:
        return "encapsulated"
    if "electrostatic" in a or "adsorption" in a:
        return "adsorption/electrostatic"
    return "unclear"


def load():
    d = pd.read_csv(os.path.join(HERE, "drug_loading_dataset.csv"))
    d["cargo"] = d.drug.map(cargo_class)
    d["coating"] = d.surface_coating.map(coating_class)
    d["attach"] = d.attachment.map(attachment_class)
    d["gold_carrier"] = d.core_material.isin(GOLD_CORES)
    return d


def features(d):
    X = pd.DataFrame(index=d.index)
    for col, cats in [("cargo", ["small molecule", "nucleic acid", "protein/peptide"]),
                      ("attach", ["covalent/thiol", "encapsulated", "adsorption/electrostatic"]),
                      ("coating", ["PEG", "chitosan", "citrate", "lipid", "silica", "polymer", "thiol ligand"]),
                      ("shape", ["sphere", "rod", "star", "shell", "cage", "cluster"])]:
        for c in cats:
            X[f"{col}={c}"] = (d[col] == c).astype(float)
    X["core_material=gold"] = (d.core_material == "gold").astype(float)
    X["doxorubicin"] = d.drug.str.contains("doxorubicin|\\bdox\\b", case=False, na=False).astype(float)
    X["log_core_nm"] = np.log10(d.core_size_nm.where(d.core_size_nm > 0))
    X["log_hd_nm"] = np.log10(d.hydrodynamic_nm.where(d.hydrodynamic_nm > 0))
    X["zeta_mV"] = d.zeta_mV
    X["definition_given"] = d.definition_given.astype(float)
    return X


def score(y, p):
    return {"r2": round(float(r2_score(y, p)), 3), "mae_pct_points": round(float(mean_absolute_error(y, p)), 2),
            "spearman": round(float(spearmanr(y, p).correlation), 3) if np.std(p) > 0 else None}


def evaluate(d, X, y, splitter, groups=None, repeats=5):
    names = ["global median", "attachment median", "Random forest"]
    res = {n: [] for n in names}
    for r in range(repeats):
        P = {n: np.zeros(len(y)) for n in names}
        if groups is not None:
            uniq = pd.unique(groups)
            perm = pd.Series(np.random.default_rng(SEED + r).permutation(len(uniq)), index=uniq)
            splits = GroupKFold(5).split(X, y, perm[groups].values)
        else:
            splits = KFold(5, shuffle=True, random_state=SEED + r).split(X)
        for tr, te in splits:
            P["global median"][te] = np.median(y[tr])
            med = pd.Series(y[tr]).groupby(d.attach.values[tr]).median()
            P["attachment median"][te] = pd.Series(d.attach.values[te]).map(med).fillna(np.median(y[tr])).values
            rf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                               RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5,
                                                     random_state=SEED, n_jobs=-1))
            P["Random forest"][te] = rf.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        for n in names:
            res[n].append(score(y, P[n]))
    return {n: {k: round(float(np.mean([s[k] for s in v if s[k] is not None])), 3)
                for k in v[0]} for n, v in res.items()}


def per_paper(g):
    pp = g.groupby("pmcid").value_pct.median()
    return {"papers": int(len(pp)), "rows": int(len(g)),
            "median_of_paper_medians": round(float(pp.median()), 1),
            "iqr_of_paper_medians": [round(float(pp.quantile(.25)), 1), round(float(pp.quantile(.75)), 1)]}


def main():
    d = load()
    out = {"rows_all": int(len(d)), "papers_all": int(d.pmcid.nunique()),
           "cargo_counts": d.cargo.value_counts().to_dict(),
           "core_material_counts": d.core_material.value_counts(dropna=False).to_dict(),
           "definition_given_share": round(float(d.definition_given.mean()), 3)}
    g = d[d.gold_carrier & (d.cargo == "small molecule")].copy()
    out["analysis_set"] = {"rows": int(len(g)), "papers": int(g.pmcid.nunique()),
                           "metric_counts": g.metric.value_counts().to_dict(),
                           "attachment_counts": g.attach.value_counts().to_dict(),
                           "top_drugs": g.drug.value_counts().head(8).to_dict(),
                           "rows_per_paper_max": int(g.pmcid.value_counts().max())}
    out["per_paper_summary"] = {m: per_paper(g[g.metric == m]) for m in
                                ["loading_efficiency_pct", "loading_content_pct", "unclear"]
                                if (g.metric == m).any()}
    out["by_attachment_loading_content"] = {
        a: per_paper(gg) for a, gg in g[g.metric == "loading_content_pct"].groupby("attach") if gg.pmcid.nunique() >= 3}
    out["by_attachment_loading_efficiency"] = {
        a: per_paper(gg) for a, gg in g[g.metric == "loading_efficiency_pct"].groupby("attach") if gg.pmcid.nunique() >= 3}
    # same-named metrics: does the reported name match the formula? (only where a definition is given)
    out["models"] = {}
    for m in ["loading_efficiency_pct", "loading_content_pct"]:
        s = g[g.metric == m].reset_index(drop=True)
        if s.pmcid.nunique() < 15:
            out["models"][m] = {"skipped": f"only {s.pmcid.nunique()} papers"}
            continue
        X, y = features(s), s.value_pct.values
        out["models"][m] = {"rows": int(len(s)), "papers": int(s.pmcid.nunique()),
                            "grouped_by_paper": evaluate(s, X, y, "group", groups=s.pmcid.values),
                            "random_row_split": evaluate(s, X, y, "random")}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
