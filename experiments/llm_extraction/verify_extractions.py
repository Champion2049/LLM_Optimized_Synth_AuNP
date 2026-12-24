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
  validation_sample.csv           random sample for people to check against the papers

The dataset has two tiers, recorded in the "tier" column:
  main    outputs/ and synth_outputs/: Claude Sonnet subagents, except 15 synth_outputs papers extracted by
          DeepSeek V4.1 Flash through the opencode agent (listed in opencode_runs.jsonl).
  second  qwen_outputs/: Qwen3-32B-AWQ, served with vLLM, on papers the main extraction did not reach.
          A mid-sized open model more often files the wrong number in a field, so each of its verified
          sizes, temperatures and times was re-checked by the same model with the surrounding text
          (run_local_judge.py -> size_judgments_v2_qwen32b.jsonl). Only sizes judged the measured diameter of
          bare gold particles (and not belonging to a nanorod) and temperatures and times judged to belong to
          the gold reaction step are kept. Its drug-loading values are not used.
          The two tiers share no papers.
manual_corrections.csv lists values removed after a model-assisted review of unusual sizes.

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
PAIRS = [(INPUTS, OUTPUTS, "main"), (f"{HERE}/synth_inputs", f"{HERE}/synth_outputs", "main"),
         (f"{HERE}/synth_inputs", f"{HERE}/qwen_outputs", "second")]
JUDGMENTS = f"{HERE}/size_judgments_v2_qwen32b.jsonl"
CORRECTIONS = f"{HERE}/manual_corrections.csv"
# Nanorod widths pass the value check as "diameters"; for the second tier they are dropped outright.
ROD_EVIDENCE = re.compile(r"\brods?\b|nanorod|AuNRs?\b|GNRs?\b|\bNRs?\b|aspect ratio|\bwidth\b|transvers|length", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)?")
SCI = re.compile(r"(\d+(?:\.\d+)?)\s*[×xX]\s*10\s*[−\-–^]?\s*(\d+)")
SCALES = (1, 1e3, 1e-3, 60, 1 / 60, 1e6, 1e-6)  # unit-prefix and h/min/s conversions only
# Reagent amounts are checked against the unit written next to the number, so that "340 mM" cannot be
# recorded as 340000 mM. Factors convert to the schema's units: mL, mM, mmol, mg.
_MU = "[µμu]"
UNITS = {
    "vol": [(r"mL|ml", 1), (_MU + r"L|" + _MU + r"l", 1e-3), (r"nL", 1e-6), (r"L(?![a-z])|l(?![a-z])", 1e3)],
    "conc": [(r"mM|mmol\s*(?:/|·|\s)\s*L|mmol\s*L\s*[−\-–]1", 1), (_MU + r"M|" + _MU + r"mol\s*/\s*L", 1e-3),
             (r"nM", 1e-6), (r"M(?![a-zA-Z])|mol\s*(?:/|·|\s)\s*L|mol\s*L\s*[−\-–]1", 1e3)],
    "mmol": [(r"mmol(?!\s*(?:/|·)?\s*L)", 1), (_MU + r"mol(?!\s*/\s*L)", 1e-3), (r"nmol", 1e-6),
             (r"mol(?!\s*(?:/|·)?\s*L)", 1e3)],
    "mass": [(r"mg", 1), (_MU + r"g", 1e-3), (r"ng", 1e-6), (r"kg", 1e6), (r"g(?![a-zA-Z])", 1e3)],
}

MOLAR_MASS = {"gold": 393.83, "citrate": 294.10, "nabh4": 37.83, "ascorbic": 176.12,
              "ctab": 364.45, "agno3": 169.87, "toab": 546.79, "tannic": 1701.2}
NAME_RX = {
    "gold": r"haucl|chloroaur|tetrachloroaur|gold\s*\(iii\)|gold chloride|aucl",
    "citrate": r"citrate|citric", "nabh4": r"borohydride|nabh", "ascorbic": r"ascorbic|ascorbate",
    "ctab": r"\bctab\b|cetyltrimethylammonium|hexadecyltrimethylammonium",
    "agno3": r"agno3|silver nitrate", "toab": r"toab|tetraoctylammonium", "tannic": r"tannic",
}
NAME_RX = {k: re.compile(v, re.I) for k, v in NAME_RX.items()}
PVP_EG = re.compile(r"polyvinylpyrrolidone|\bpvp\b|ethylene glycol|diethylene glycol", re.I)
BOROHYDRIDE = re.compile(r"borohydride|bh4", re.I)
# Reduction by a plant, fungal, algal or bacterial preparation, whose active chemistry no recipe states.
BIOGENIC = re.compile(r"extract|\bleaf|leaves|peel|fruit|\bplant|juice|\btea\b|honey|fung|bacteri|yeast|alga|microb|"
                      r"culture|supernatant|biomass|mycel|latex", re.I)
THIOL = re.compile(r"thiol|-sh\b|\bsh\)|mercapto|tiopronin|glutathione|\bgsh\b|cysteine|cysteamine|lipoic|\bddt\b|\bmua\b|\bmpa\b|nibc|toluene", re.I)


def route_rule(names, seeded, shape, temp, llm_route):
    """Route from the reagents named in a recipe, by fixed rule, so that the route used for
    grouping and baselines does not depend on which language model labelled it. A record
    that names no reagents at all gives the rule nothing to work with and keeps the
    extractor's label; such records carry no recipe features either."""
    if not any(names):
        return llm_route or "Other"
    has = {k for k, rx in NAME_RX.items() if any(rx.search(n) for n in names)}
    bh4 = any(BOROHYDRIDE.search(n) for n in names)
    if "ctab" in has and ("agno3" in has or shape == "rod"):
        return "Seed-Mediated (CTAB rods)"
    if seeded or ("ctab" in has and bh4):  # growth steps, and the CTAB seeds made for them
        return "Seed-Mediated (spheres)"
    if any(BIOGENIC.search(n) for n in names):
        return "Biogenic"
    if "toab" in has or (bh4 and any(THIOL.search(n) for n in names)):
        return "Brust-Schiffrin"
    if bh4 and "citrate" in has:
        return "Citrate-NaBH4"
    if bh4:
        return "Borohydride"
    if "citrate" in has and not bh4 and (temp is None or temp >= 70):
        return "Turkevich"
    if any(PVP_EG.search(n) for n in names):
        return "Polyol"
    return "Other"


stats = Counter()


GOLD_NAME = re.compile(r"gold|\bAu|HAuCl|AuCl|auric|aurate|chloroaur", re.I)
# Salts of other metals that the second-tier model sometimes entered in the slot for the gold source.
OTHER_METAL = re.compile(r"AgNO3|silver|copper|cupric|CuSO4|CuCl|nickel|NiCl|pallad|PdCl|platin|PtCl", re.I)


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


_NUMSCI = re.compile(r"(\d+(?:[.,]\d+)?)(?:\s*[×xX·∙⋅*]\s*10\s*\^?\s*([−\-–]?)\s*(\d+))?")


def unit_after(text, dim):
    """Conversion factor of a unit of this dimension at the start of text (after an optional hyphen), else None."""
    for pattern, factor in UNITS[dim]:
        if re.match(r"\s*-?\s*(?:" + pattern + ")", text):
            return factor
    return None


def check_amount(value, evidence, source, dim):
    """check(), plus a unit test: if the number the value came from is written with a unit of this
    dimension, the value must equal that number converted from that unit (so "340 mM" cannot become
    340000 mM). A number without its own unit (e.g. early items of "2.5, 1.9 and 1.2 mL") falls back
    to check()'s scale rule."""
    v = check(value, evidence, source, "reagent amount")
    if v is None:
        return None
    ev, target, seen_unit = norm(evidence), abs(v), False
    for m in _NUMSCI.finditer(ev):
        n = float(m.group(1).replace(",", "."))
        if m.group(3):
            n *= 10 ** (-int(m.group(3)) if m.group(2) else int(m.group(3)))
        f = unit_after(ev[m.end():], dim)
        if f is None:
            if any(abs(n * sc - target) <= 1e-9 + 0.005 * max(target, 1e-12) for sc in SCALES):
                return v  # unitless occurrence of a matching number: old rule
            continue
        seen_unit = True
        if abs(n * f - target) <= 1e-9 + 0.005 * max(target, 1e-12):
            return v
    if seen_unit:  # the number only appears with a unit that converts to something else
        stats["reagent amount: verified"] -= 1
        stats["reagent amount: unit mismatch"] += 1
        return None
    return v


def reagent_parts(r, source):
    """Verified pieces of one reagent entry: (key, {vol, conc, mmol, mass})."""
    ev = r.get("evidence")
    parts = {
        "vol": check_amount(r.get("volume_mL"), ev, source, "vol"),
        "conc": check_amount(r.get("concentration_mM"), ev, source, "conc"),
        "mmol": check_amount(r.get("amount_mmol"), ev, source, "mmol"),
        "mass": check_amount(r.get("mass_mg"), ev, source, "mass"),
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
    if not isinstance(obj, dict):  # a bare value with no evidence span cannot be verified
        return check(obj, None, source, kind)
    return check(obj.get("value"), obj.get("evidence"), source, kind)


def load_judgments():
    """(paper key, synthesis id, kind) -> category from the second-pass check of the Qwen values."""
    if not os.path.exists(JUDGMENTS):
        return {}
    out = {}
    for line in open(JUDGMENTS, encoding="utf-8"):
        if line.strip():
            j = json.loads(line)
            _, key, sid, kind, _ = j["id"].split("|")
            out[(key, sid, kind)] = j["category"]
    return out


def second_tier_filter(row, s, key, judged, tier_stats):
    """Drop Qwen values the second-pass check did not accept."""
    keep = {"size": "measured_diameter", "temperature": "gold_reaction_step", "time": "gold_reaction_step"}
    for kind, col in (("size", "tem_diameter_nm"), ("temperature", "temperature_c"), ("time", "time_min")):
        if row[col] is None:
            continue
        cat = judged.get((key, str(s.get("id")), kind))
        ok = cat == keep[kind]
        if ok and kind == "size":
            ev = ((s.get("product") or {}).get("tem_diameter_nm") or {}).get("evidence") or ""
            ok = "rod" not in str(row["shape"] or "").lower() and not ROD_EVIDENCE.search(ev)
            if not ok:
                tier_stats["second tier: size dropped (nanorod)"] += 1
        if not ok:
            if cat != keep[kind]:
                tier_stats[f"second tier: {kind} dropped ({cat or 'not checked'})"] += 1
            row[col] = None
            if kind == "size":
                row["tem_sd_nm"] = None
        else:
            tier_stats[f"second tier: {kind} kept"] += 1


def main():
    global stats
    syn_rows, dl_rows = [], []
    judged = load_judgments()
    corrections = pd.read_csv(CORRECTIONS) if os.path.exists(CORRECTIONS) else pd.DataFrame(columns=["key", "synthesis_id", "field"])
    fixes = {(r.key, r.synthesis_id): [] for r in corrections.itertuples()}
    for r in corrections.itertuples():
        fixes[(r.key, r.synthesis_id)].append(r.field)
    tier_stats = {"main": Counter(), "second": Counter()}
    outs = [(src_dir, o, tier) for src_dir, out_dir, tier in PAIRS
            for o in sorted(glob.glob(f"{out_dir}/*.json"))]
    for src_dir, out, tier in outs:
        stats = tier_stats[tier]  # check() counts into the current tier's counter
        key = os.path.splitext(os.path.basename(out))[0]
        src_path = f"{src_dir}/{key}.txt"
        if not os.path.exists(src_path):
            stats["output without input"] += 1
            continue
        source = norm(open(src_path, encoding="utf-8").read())
        try:
            ex = json.load(open(out, encoding="utf-8-sig"))  # some agents write a BOM
        except json.JSONDecodeError:
            stats["unparseable output"] += 1
            continue
        stats["papers"] += 1
        doi = ex.get("doi") if ex.get("doi") not in (None, "", "nan") else key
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
            names = [r.get("name") or "" for r in s.get("reagents") or []]
            # Seeded growth adds gold to seeds; a seed link on a step with no gold reagent is a
            # coating or ligand exchange of existing particles, not growth.
            adds_gold = any(r.get("role") == "gold" for r in s.get("reagents") or [])
            seeded = adds_gold and (bool(s.get("uses_seed_from")) or any(r.get("role") == "seed" for r in s.get("reagents") or []))
            if tier == "second":  # boiling inferred without a checked temperature is not trusted here
                temp = field(t, source, "temperature")
            row = {
                "doi": doi, "key": key, "tier": tier, "id": s.get("id"), "source": s.get("source"), "route": s.get("route"),
                "route_rule": route_rule(names, seeded, p.get("shape"), temp, s.get("route")),
                "uses_seed_from": s.get("uses_seed_from"), "shape": p.get("shape"),
                # Reagents are listed but none is a gold source: a polymer or silica particle, or a ligand
                # exchange on finished particles. Not a gold synthesis, so left out of the modelling set.
                "no_gold_source": bool(names) and not any(GOLD_NAME.search(n) for n in names) and (
                    not adds_gold or all(OTHER_METAL.search(r.get("name") or "") for r in s["reagents"] if r.get("role") == "gold")),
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
            if tier == "second":
                second_tier_filter(row, s, key, judged, stats)
            for col in fixes.get((key, str(s.get("id"))), []):
                row[col] = None
                stats["manual correction"] += 1
                if col == "tem_diameter_nm":
                    row["tem_sd_nm"] = None
            by_id[row["id"]] = row
            syn_rows.append(row)
        # attach seed properties to growth steps
        for row in by_id.values():
            seed = by_id.get(row["uses_seed_from"])
            if seed:
                row["seed_diameter_nm"] = seed["tem_diameter_nm"]
                row["seed_au_mmol"] = seed["au_mmol"]
                row["seed_total_volume_ml"] = seed["total_volume_ml"]
        for dl in (ex.get("drug_loading") or []) if tier == "main" else []:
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

    stats = tier_stats["main"]
    summary = dict(sorted(stats.items()))
    kinds = {k.split(":")[0] for k in stats if ":" in k}
    summary["verification_rate"] = {k: round(stats[f"{k}: verified"] / stats[f"{k}: reported"], 3)
                                    for k in kinds if stats[f"{k}: reported"]}
    q = tier_stats["second"]
    second = {k: v for k, v in sorted(q.items()) if k in ("papers", "syntheses") or k.startswith("second tier")}
    if len(syn):
        qs = syn[syn.tier == "second"]
        second["syntheses with TEM size"] = int(qs.tem_diameter_nm.notna().sum())
        second["described spheres with TEM size and gold amount"] = int(
            ((qs.source == "described") & (qs["shape"] == "sphere") & qs.tem_diameter_nm.notna() & qs.au_mmol.notna()).sum())
        syn_all, syn = syn, syn[syn.tier == "main"]
    summary["second_tier"] = second
    if len(syn):
        summary["syntheses with TEM size"] = int(syn.tem_diameter_nm.notna().sum())
        summary["described spheres with TEM size and gold amount"] = int(
            ((syn.source == "described") & (syn["shape"] == "sphere") & syn.tem_diameter_nm.notna() & syn.au_mmol.notna()).sum())
        summary["drug loading values"] = len(dl_rows)
    summary["manual corrections"] = int(stats["manual correction"])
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
