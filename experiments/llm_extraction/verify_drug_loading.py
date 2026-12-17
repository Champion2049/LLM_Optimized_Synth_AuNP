"""Verify drug-loading extractions and build the drug-loading dataset.

Reads drug_outputs/<PMCID>.json (written by following DRUG_LOADING_PROMPT.md) and the matching
drug_inputs/<PMCID>.txt. Every numeric value is kept only if its evidence appears verbatim in the
input and contains the number (same rule as verify_extractions.check). Loading values must also
lie in (0, 100].

Writes:
  drug_loading_dataset.csv         one row per verified measurement
  drug_loading_summary.json        verification rates and dataset counts
  drug_loading_validation_sample.csv  40 random measurements for hand checking

Usage: python experiments/llm_extraction/verify_drug_loading.py
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from verify_extractions import check, norm, stats  # noqa: E402

HERE = os.path.dirname(__file__)
INPUTS, OUTPUTS = os.path.join(HERE, "drug_inputs"), os.path.join(HERE, "drug_outputs")
MASS_OUTPUTS = os.path.join(HERE, "drug_outputs_mass")  # second pass: mass-ratio values (MASS_RATIO_PROMPT.md)
TO_PCT = {"mg/g": 0.1, "ug/mg": 0.1, "mg/mg": 100.0}  # mass of drug per mass of carrier -> % w/w


def sub(obj, source, kind):
    if not isinstance(obj, dict):
        return None
    return check(obj.get("value"), obj.get("evidence"), source, kind)


def main():
    rows, papers, empty = [], 0, 0
    for path in sorted(glob.glob(os.path.join(OUTPUTS, "*.json"))):
        base = os.path.splitext(os.path.basename(path))[0]
        src = os.path.join(INPUTS, base + ".txt")
        if not os.path.exists(src):
            continue
        try:
            out = json.load(open(path, encoding="utf-8"))
        except json.JSONDecodeError:
            stats["unparseable output"] += 1
            continue
        papers += 1
        source = norm(open(src, encoding="utf-8").read())
        ms = out.get("measurements") or []
        if not ms:
            empty += 1
        for i, m in enumerate(ms):
            v = check(m.get("value"), m.get("evidence"), source, "loading value")
            if v is None:
                continue
            if not 0 < v <= 100:
                stats["loading value: outside (0,100]"] += 1
                continue
            rows.append({
                "pmcid": base, "doi": out.get("doi"), "idx": i,
                "drug": (m.get("drug") or "").strip().lower(),
                "metric": m.get("metric"), "value_pct": v,
                "sd": check(m.get("sd"), m.get("evidence"), source, "loading sd"),
                "definition_given": bool(m.get("definition_given")),
                "core_material": m.get("core_material"), "shape": m.get("shape"),
                "core_size_nm": sub(m.get("core_size_nm"), source, "core size"),
                "hydrodynamic_nm": sub(m.get("hydrodynamic_nm"), source, "hydrodynamic size"),
                "zeta_mV": sub(m.get("zeta_mV"), source, "zeta"),
                "surface_coating": m.get("surface_coating"), "attachment": m.get("attachment"),
                "feed_ratio": sub(m.get("drug_to_carrier_feed_ratio"), source, "feed ratio"),
                "feed_ratio_unit": (m.get("drug_to_carrier_feed_ratio") or {}).get("unit"),
                "loading_pH": sub(m.get("loading_pH"), source, "loading pH"),
                "condition_label": m.get("condition_label"),
                "evidence": m.get("evidence"),
            })
    # Mass-ratio pass: the raw number is verified against its evidence, then converted to % w/w and
    # recorded as loading content.
    for path in sorted(glob.glob(os.path.join(MASS_OUTPUTS, "*.json"))):
        base = os.path.splitext(os.path.basename(path))[0]
        src = os.path.join(INPUTS, base + ".txt")
        if not os.path.exists(src):
            continue
        try:
            out = json.load(open(path, encoding="utf-8"))
        except json.JSONDecodeError:
            stats["unparseable output"] += 1
            continue
        source = norm(open(src, encoding="utf-8").read())
        for i, m in enumerate(out.get("measurements") or []):
            factor = TO_PCT.get(str(m.get("unit")).replace("µ", "u").replace("μ", "u"))
            raw = check(m.get("value"), m.get("evidence"), source, "mass-ratio value")
            if raw is None or factor is None:
                continue
            v = raw * factor
            if not 0 < v <= 100:
                stats["mass-ratio value: outside (0,100] after conversion"] += 1
                continue
            sd = check(m.get("sd"), m.get("evidence"), source, "loading sd")
            rows.append({
                "pmcid": base, "doi": None, "idx": 1000 + i,
                "drug": (m.get("drug") or "").strip().lower(),
                "metric": "loading_content_pct", "value_pct": v,
                "sd": sd * factor if sd is not None else None,
                "definition_given": False, "source": f"mass ratio ({m.get('unit')}, {m.get('basis')})",
                "core_material": m.get("core_material"), "shape": m.get("shape"),
                "core_size_nm": sub(m.get("core_size_nm"), source, "core size"),
                "hydrodynamic_nm": sub(m.get("hydrodynamic_nm"), source, "hydrodynamic size"),
                "zeta_mV": sub(m.get("zeta_mV"), source, "zeta"),
                "surface_coating": m.get("surface_coating"), "attachment": m.get("attachment"),
                "feed_ratio": None, "feed_ratio_unit": None, "loading_pH": None,
                "condition_label": m.get("condition_label"), "evidence": m.get("evidence"),
            })
    df = pd.DataFrame(rows)
    df["source"] = df.get("source", pd.Series(index=df.index, dtype=object)).fillna("percentage")
    df.to_csv(os.path.join(HERE, "drug_loading_dataset.csv"), index=False)

    kinds = sorted({k.split(":")[0] for k in stats if k.endswith(": reported")})
    summary = dict(sorted(stats.items()))
    summary["verification_rate"] = {k: round(stats[f"{k}: verified"] / stats[f"{k}: reported"], 3)
                                    for k in kinds if stats[f"{k}: reported"]}
    summary.update({"papers": papers, "papers with no loading value": empty,
                    "verified measurements": len(df)})
    if len(df):
        summary["papers with a verified measurement"] = int(df.pmcid.nunique())
        summary["by metric"] = df.metric.value_counts().to_dict()
        summary["top drugs"] = df.drug.value_counts().head(10).to_dict()
        summary["median value by metric"] = df.groupby("metric").value_pct.median().round(1).to_dict()
        summary["definition given (share)"] = round(float(df.definition_given.mean()), 3)
        summary["with core size"] = int(df.core_size_nm.notna().sum())
        sample = df.sample(min(40, len(df)), random_state=0)[
            ["pmcid", "doi", "drug", "metric", "value_pct", "condition_label", "evidence"]].copy()
        for c in ("value_ok", "metric_ok", "notes"):
            sample[c] = ""
        sample.to_csv(os.path.join(HERE, "drug_loading_validation_sample.csv"), index=False)
    with open(os.path.join(HERE, "drug_loading_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
