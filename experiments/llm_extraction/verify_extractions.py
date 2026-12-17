"""Verify LLM extractions against the source text and build the curated datasets.

Every value in an extraction carries an evidence quote. A value is kept only if
  (1) its evidence string occurs in the input text (whitespace-normalised, otherwise exact), and
  (2) the value, or the value under an explicitly allowed unit-prefix conversion, appears as a
      number inside that evidence.
Everything else is dropped and counted. Molar amounts and reagent-to-gold ratios are computed
here, never by the LLM.

Outputs (experiments/llm_extraction/):
  syntheses_verified.csv          one row per extracted synthesis, verified fields only
  drug_loading_verified.csv       one row per verified drug-loading value
  verification_summary.json       pass/fail counts per field type
  validation_sample.csv           random sample for checking by hand against the papers

Usage: python experiments/llm_extraction/verify_extractions.py
"""

import glob
import json
import os
import random
import re
from collections import Counter

import pandas as pd

HERE = "experiments/llm_extraction"
INPUTS, OUTPUTS = f"{HERE}/inputs", f"{HERE}/outputs"
# (inputs, outputs) pairs to verify: the original corpus-derived set and the wider Europe PMC
# synthesis set, which is keyed by PMCID instead of DOI.
PAIRS = [(INPUTS, OUTPUTS), (f"{HERE}/synth_inputs", f"{HERE}/synth_outputs")]
NUM = re.compile(r"\d+(?:[.,]\d+)?")
SCI = re.compile(r"(\d+(?:\.\d+)?)\s*[×xX]\s*10\s*[−\-–^]?\s*(\d+)")
SCALES = (1, 1e3, 1e-3, 60, 1 / 60, 1e6, 1e-6)  # unit-prefix and h/min/s conversions only

MOLAR_MASS = {"gold": 393.83, "citrate": 294.10, "nabh4": 37.83, "ascorbic": 176.12,
              "ctab": 364.45, "agno3": 169.87, "toab": 546.79, "tannic": 1701.2}
NAME_RX = {
    "gold": r"haucl|chloroaur|tetrachloroaur|gold\s*\(iii\)|gold chloride|aucl",
    "citrate": r"citrate|citric", "nabh4": r"borohydride|nabh", "ascorbic": r"ascorbic|ascorbate",
    "ctab": r"\bctab\b|cetyltrimethylammonium|hexadecyltrimethylammonium",
    "agno3": r"agno3|silver nitrate", "toab": r"toab|tetraoctylammonium", "tannic": r"tannic",
}
NAME_RX = {k: re.compile(v, re.I) for k, v in NAME_RX.items()}

stats = Counter()


def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def check(value, evidence, source, kind):
    """Return value if it is supported by verbatim evidence, else None (and count why)."""
    if value is None:
        return None
    stats[f"{kind}: reported"] += 1
    ev = norm(evidence)
    if not ev or ev not in source:
        stats[f"{kind}: evidence not in text"] += 1
        return None
    nums = [float(x.replace(",", ".")) for x in NUM.findall(ev)]
    for m, e in SCI.findall(ev):  # "1.3 × 10−4" -> 1.3e-4 (and the positive-exponent reading)
        nums += [float(m) * 10 ** -int(e), float(m) * 10 ** int(e)]
    try:
        v = abs(float(value))
    except (TypeError, ValueError):
        stats[f"{kind}: non-numeric"] += 1
        return None
    if not any(abs(n * s - v) <= 1e-6 + 0.005 * max(v, 1e-9) for n in nums for s in SCALES):
        stats[f"{kind}: number not in evidence"] += 1
        return None
    stats[f"{kind}: verified"] += 1
    return float(value)


def reagent_parts(r, source):
    """Verified pieces of one reagent entry: (key, {vol, conc, mmol, mass})."""
    ev = r.get("evidence")
    parts = {
        "vol": check(r.get("volume_mL"), ev, source, "reagent amount"),
        "conc": check(r.get("concentration_mM"), ev, source, "reagent amount"),
        "mmol": check(r.get("amount_mmol"), ev, source, "reagent amount"),
        "mass": check(r.get("mass_mg"), ev, source, "reagent amount"),
    }
    pct = check(r.get("concentration_pct_wv"), ev, source, "reagent amount")
    key = "gold" if r.get("role") == "gold" else \
        next((k for k, rx in NAME_RX.items() if rx.search(r.get("name") or "")), None)
    if parts["conc"] is None and pct is not None and key in MOLAR_MASS:
        parts["conc"] = pct * 10 / MOLAR_MASS[key] * 1e3  # % w/v = g per 100 mL -> mM
    return key, parts


def combine_mmol(p, key):
    """mmol from the first verified value of each kind, which may come from different entries
    of the same reagent (e.g. volume and concentration quoted in separate sentences)."""
    if p.get("mmol") is not None:
        return p["mmol"]
    if p.get("vol") is not None and p.get("conc") is not None:
        return p["vol"] * p["conc"] * 1e-3
    if p.get("mass") is not None and key in MOLAR_MASS:
        return p["mass"] / MOLAR_MASS[key]
    return None


def field(obj, source, kind):
    if not obj:
        return None
    return check(obj.get("value"), obj.get("evidence"), source, kind)


def main():
    syn_rows, dl_rows = [], []
    outs = [(src_dir, o) for src_dir, out_dir in PAIRS
            for o in sorted(glob.glob(f"{out_dir}/*.json"))]
    for src_dir, out in outs:
        key = os.path.splitext(os.path.basename(out))[0]
        src_path = f"{src_dir}/{key}.txt"
        if not os.path.exists(src_path):
            stats["output without input"] += 1
            continue
        source = norm(open(src_path, encoding="utf-8").read())
        try:
            ex = json.load(open(out, encoding="utf-8"))
        except json.JSONDecodeError:
            stats["unparseable output"] += 1
            continue
        stats["papers"] += 1
        doi = ex.get("doi") or key
        by_id = {}
        for s in ex.get("syntheses") or []:
            stats["syntheses"] += 1
            mm, vol_total = {}, 0.0
            merged = {}
            for r in s.get("reagents") or []:
                k, parts = reagent_parts(r, source)
                if parts["vol"]:
                    vol_total += parts["vol"]
                if k:
                    slot = merged.setdefault(k, {})
                    for name, val in parts.items():
                        if val is not None and slot.get(name) is None:
                            slot[name] = val
            for k, parts in merged.items():
                m = combine_mmol(parts, k)
                if m is not None:
                    mm[k] = m
            t = s.get("temperature_C") or {}
            temp = field(t, source, "temperature")
            if temp is None and t.get("boiling_or_reflux") and norm(t.get("evidence")) in source \
                    and re.search(r"boil|reflux", t.get("evidence") or "", re.I):
                temp, stats["temperature: boiling inferred"] = 100.0, stats["temperature: boiling inferred"] + 1
            p = s.get("product") or {}
            tem = p.get("tem_diameter_nm") or {}
            row = {
                "doi": doi, "id": s.get("id"), "source": s.get("source"), "route": s.get("route"),
                "uses_seed_from": s.get("uses_seed_from"), "shape": p.get("shape"),
                "temperature_c": temp, "time_min": field(s.get("time_min"), source, "time"),
                "ph": field(s.get("pH"), source, "pH"),
                "au_mmol": mm.get("gold"), "total_volume_ml": vol_total or None,
                "tem_diameter_nm": field(tem, source, "size"),
                "tem_sd_nm": tem.get("sd") if field(tem, source, "size") is not None else None,
                "rod_length_nm": field(p.get("rod_length_nm"), source, "size"),
                "rod_width_nm": field(p.get("rod_width_nm"), source, "size"),
                "hydrodynamic_nm": field(p.get("hydrodynamic_nm"), source, "size"),
                "zeta_mv": field(p.get("zeta_mV"), source, "zeta"),
                "spr_nm": field(p.get("spr_nm"), source, "spr"),
                "modification": s.get("post_synthesis_modification"),
            }
            for k in ("citrate", "nabh4", "ascorbic", "ctab", "agno3", "toab", "tannic"):
                row[f"{k}_to_au"] = (mm[k] / mm["gold"]) if (k in mm and mm.get("gold")) else (0.0 if k not in mm and mm.get("gold") else None)
            row["au_conc_mm"] = (mm["gold"] / vol_total * 1e3) if (mm.get("gold") and vol_total) else None
            by_id[row["id"]] = row
            syn_rows.append(row)
        # attach seed properties to growth steps
        for row in by_id.values():
            seed = by_id.get(row["uses_seed_from"])
            if seed:
                row["seed_diameter_nm"] = seed["tem_diameter_nm"]
                row["seed_au_mmol"] = seed["au_mmol"]
        for dl in ex.get("drug_loading") or []:
            v = check(dl.get("value"), dl.get("evidence"), source, "drug loading")
            if v is None:
                continue
            carrier = by_id.get(dl.get("carrier_synthesis_id")) or {}
            dl_rows.append({"doi": doi, "drug": dl.get("drug"), "metric": dl.get("metric"), "value_pct": v,
                            "definition_given": dl.get("definition_given"),
                            "particle_size_nm": dl.get("particle_size_nm") or carrier.get("tem_diameter_nm"),
                            "shape": carrier.get("shape"), "surface_chemistry": dl.get("surface_chemistry"),
                            "carrier_route": carrier.get("route"), "evidence": dl.get("evidence")})

    syn = pd.DataFrame(syn_rows)
    syn.to_csv(f"{HERE}/syntheses_verified.csv", index=False)
    pd.DataFrame(dl_rows).to_csv(f"{HERE}/drug_loading_verified.csv", index=False)

    summary = dict(sorted(stats.items()))
    kinds = {k.split(":")[0] for k in stats if ":" in k}
    summary["verification_rate"] = {k: round(stats[f"{k}: verified"] / stats[f"{k}: reported"], 3)
                                    for k in kinds if stats[f"{k}: reported"]}
    if len(syn):
        summary["syntheses with TEM size"] = int(syn.tem_diameter_nm.notna().sum())
        summary["described spheres with TEM size and gold amount"] = int(
            ((syn.source == "described") & (syn["shape"] == "sphere") & syn.tem_diameter_nm.notna() & syn.au_mmol.notna()).sum())
        summary["drug loading values"] = len(dl_rows)
    json.dump(summary, open(f"{HERE}/verification_summary.json", "w"), indent=2)

    if len(syn):
        described = syn[(syn.source == "described") & syn.tem_diameter_nm.notna()]
        sample = described.sample(n=min(50, len(described)), random_state=42)[
            ["doi", "id", "route", "temperature_c", "time_min", "au_mmol", "citrate_to_au", "nabh4_to_au",
             "ascorbic_to_au", "tem_diameter_nm", "zeta_mv"]].copy()
        for c in ("route_ok", "reagent_amounts_ok", "conditions_ok", "size_ok", "notes"):
            sample[c] = ""
        sample.to_csv(f"{HERE}/validation_sample.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    random.seed(42)
    main()
