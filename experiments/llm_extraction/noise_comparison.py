"""Size spread of mined and verified labels on the same papers.

Comparing the spread of the mined corpus with the spread of the verified set mixes two things: how the size was
extracted, and which papers each set contains. Two paired comparisons hold the papers fixed:

* shared papers: papers that are in both the text-mined corpus and the verified set, with a sphere size from each;
* mining rule on the verified papers: the corpus pipeline's size rule (every nanometre value attached to a
  particle word and a size word, then the median over the paper) re-implemented with regular expressions and run
  on the same texts the verified sizes come from. The re-implementation is checked on the shared papers.

One row per paper: a paper with several Turkevich recipes enters with its median verified size (log scale).
Intervals are percentile bootstraps over papers (10,000 resamples, same resample for both methods).

Usage: python experiments/llm_extraction/noise_comparison.py   (writes exp_noise_comparison.json and
experiments/llm_extraction/noise_comparison_pairs.csv)
"""

import json
import os
import re
import statistics
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import build_real_dataset as B  # noqa: E402
import curated_models as M  # noqa: E402
import verify_extractions as V  # noqa: E402

MOR = sorted(B.SPHERE_WORDS | B.ROD_WORDS | set().union(*B.OTHER_SHAPES.values()), key=len, reverse=True)
MOR_RX = re.compile(r"(?<![a-z])(" + "|".join(map(re.escape, MOR)) + r")(?![a-z])", re.I)
MES_RX = re.compile(r"hydrodynamic|diameters?|sizes?|radius|radii|lengths?|widths?|thickness|wavelength|absor\w+|peak|"
                    r"\bspr\b|\blspr\b|plasmon|excitation|emission|\bband\b", re.I)
NOT_SIZE = re.compile(r"wavelength|absor|peak|spr|plasmon|excitation|emission|band", re.I)
SIZ_RX = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(±|\+/-|\+-|-|–|~|to)\s*(\d+(?:\.\d+)?))?\s*nm\b", re.I)


def mined_size(text):
    """The corpus size rule on raw text: each value takes the nearest preceding particle word and size word."""
    vals = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        mors = [(m.start(), m.group(1).lower()) for m in MOR_RX.finditer(sent)]
        mess = [(m.start(), m.group(0).lower()) for m in MES_RX.finditer(sent)]
        for m in SIZ_RX.finditer(sent):
            a, op, b = float(m.group(1)), m.group(2), m.group(3)
            v = a if (not op or op in ("±", "+/-", "+-")) else (a + float(b)) / 2
            mor = next((w for p, w in reversed(mors) if p < m.start()), "")
            mes = next((w for p, w in reversed(mess) if p < m.start() and m.start() - p < 120), "")
            if not 0.5 <= v <= 500 or B.shape_of(mor) != "sphere" or "hydrodynamic" in mes or NOT_SIZE.search(mes):
                continue
            if mes in B.DIAMETER_MES:
                vals.append(v * 2 if mes.startswith("radi") else v)
    return statistics.median(vals) if vals else np.nan


def spread(x):
    x = np.asarray(x, float)
    return {"n": len(x), "median_nm": round(float(np.median(x)), 1), "log_sd": round(float(np.std(np.log(x))), 3),
            "p10_p90_nm": [round(float(np.quantile(x, q)), 1) for q in (.1, .9)]}


def paired(df, mined, seed=0):
    """Spread by each method on the same papers, with a bootstrap interval for each and for their ratio."""
    d = df[df[mined].between(1, 300) & df.verified_nm.notna()]
    lm, lv = np.log(d[mined].values), np.log(d.verified_nm.values)
    ix = np.random.default_rng(seed).integers(0, len(d), (10_000, len(d)))
    sm, sv = lm[ix].std(1), lv[ix].std(1)
    ci = lambda a: [round(float(q), 2) for q in np.quantile(a, [.025, .975])]
    r = np.exp(np.abs(lm - lv))
    return {"papers": len(d), "mined": {**spread(d[mined]), "log_sd_ci": ci(sm)},
            "verified": {**spread(d.verified_nm), "log_sd_ci": ci(sv)},
            "sd_ratio": round(float(lm.std() / lv.std()), 2), "sd_ratio_ci": ci(sm / np.maximum(sv, 1e-9)),
            "same_within_1.25": round(float(np.mean(r <= 1.25)), 3), "off_by_more_than_2": round(float(np.mean(r > 2)), 3)}


def text_of(key):
    for folder in ("inputs", "synth_inputs"):
        p = os.path.join(HERE, folder, key + ".txt")
        if os.path.exists(p):
            return V.norm(open(p, encoding="utf-8").read())
    return None


def main():
    corpus = pd.read_csv(M.CORPUS)
    corpus = corpus[corpus.size_nm.notna() & corpus.route.ne("Seed-Mediated (rod)") & corpus.dominant_shape.eq("sphere")]
    corpus["doi_l"] = corpus.doi.str.lower()
    v = M.load()
    v["doi_l"] = v.doi.str.lower()
    v["std"] = v.route.eq("Turkevich") & v.citrate_to_au.between(3, 5) & v.temperature_c.between(95, 105)

    def per_paper(d):
        g = d.groupby("doi_l").agg(key=("key", "first"), verified_nm=("size_nm", lambda s: float(np.exp(np.log(s).median()))))
        g["corpus_nm"] = corpus.drop_duplicates("doi_l").set_index("doi_l").size_nm.reindex(g.index)
        g["rule_nm"] = [mined_size(text_of(k) or "") for k in g.key]
        return g.reset_index()

    sets = {"all routes": per_paper(v), "Turkevich": per_paper(v[v.route.eq("Turkevich")]),
            "standard Turkevich protocol": per_paper(v[v["std"]])}
    out = {"shared_papers": {n: paired(g, "corpus_nm") for n, g in sets.items() if g.corpus_nm.notna().sum() >= 5},
           "mining_rule_on_verified_papers": {n: paired(g, "rule_nm") for n, g in sets.items()}}
    # Does the re-implemented rule behave like the corpus pipeline? Checked where both exist.
    g = sets["all routes"]
    c = g[g.corpus_nm.notna() & g.rule_nm.notna()]
    r = np.exp(np.abs(np.log(c.corpus_nm) - np.log(c.rule_nm)))
    out["rule_vs_corpus"] = {"papers": len(c), "same_within_1.25": round(float((r <= 1.25).mean()), 3),
                             "corpus_log_sd": round(float(np.log(c.corpus_nm).std(ddof=0)), 3),
                             "rule_log_sd": round(float(np.log(c.rule_nm).std(ddof=0)), 3)}
    std_c = corpus[corpus.route.eq("Turkevich") & corpus.citrate_to_au.between(3, 5) & corpus.temperature_c.between(95, 105)]
    out["unpaired_as_first_reported"] = {"mined": spread(std_c.size_nm), "verified": spread(v[v["std"]].size_nm)}
    pd.concat([g.assign(subset=n) for n, g in sets.items()]).to_csv(os.path.join(HERE, "noise_comparison_pairs.csv"), index=False)
    json.dump(out, open("exp_noise_comparison.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
