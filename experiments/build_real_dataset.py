"""Build a real AuNP synthesis dataset from the text-mined corpus.

Source: aunp-synthesis_dataset_2021-9-14.json.zip (Cruse et al., the text-mined gold
nanoparticle synthesis corpus cited in the paper). One output row per paper.

What is extracted, and how:

* Route. Assigned from the reagents a paper's recipe paragraphs name, with an explicit
  rule order (see ``assign_route``). Papers matching no rule, or several incompatible ones,
  are dropped and counted, never guessed.
* Reagent amounts. Taken from the structured ``materials_and_quantities`` field and
  converted to millimoles using molar masses (mass units) or volume x concentration.
  Molar ratios to gold are computed from the first recipe paragraph that names both gold
  and the reagent, so seed and growth steps are not summed together.
* Temperature and time. The hottest step of the synthesis and that step's duration.
* Particle size. Each size mention in a characterization paragraph is tied, by token
  order, to the nearest preceding morphology word and measurement word. Only mentions in
  nanometres, attached to a gold-particle word, and measured as a diameter or size are
  kept. Hydrodynamic (DLS) sizes are kept in a separate column because they are
  systematically larger than TEM diameters. Rods keep length and width separately.

Every row records the evidence it was built from (counts, the size values used), and
``real_dataset_audit_sample.csv`` lists a random sample for checking by hand against the
original papers.

Usage (from the repository root):
    python experiments/build_real_dataset.py
"""

import json
import random
import re
import statistics
import zipfile
from collections import Counter

import pandas as pd

CORPUS_ZIP = "aunp-synthesis_dataset_2021-9-14.json.zip"
CORPUS_MEMBER = "aunp-synthesis_dataset_2021-9-14.json"
OUT_CSV = "experiments/real_aunp_dataset.csv"
AUDIT_CSV = "experiments/real_dataset_audit_sample.csv"
COUNTS_JSON = "experiments/real_dataset_counts.json"

# ---------------------------------------------------------------- reagents
# name -> (regex on material string, molar mass g/mol used for mass units)
REAGENTS = {
    "gold":     (r"haucl|chloroaur|tetrachloroaur|gold\s*\(iii\)|gold chloride|aucl", 393.83),
    "citrate":  (r"citrate|citric", 294.10),
    "nabh4":    (r"borohydride|nabh", 37.83),
    "ascorbic": (r"ascorbic|ascorbate", 176.12),
    "ctab":     (r"\bctab\b|cetyltrimethylammonium bromide|hexadecyltrimethylammonium bromide"
                 r"|cetyl trimethylammonium bromide", 364.45),
    "agno3":    (r"agno3|silver nitrate", 169.87),
    "toab":     (r"toab|tetraoctylammonium|tetra-n-octylammonium", 546.79),
    "eg":       (r"ethylene glycol", 62.07),
    "pvp":      (r"\bpvp\b|polyvinylpyrrolidone|poly\s*\(\s*vinyl\s*pyrrolidone|polyvinyl pyrrolidone", None),
    "tannic":   (r"tannic", 1701.2),
    "naoh":     (r"\bnaoh\b|sodium hydroxide", 40.00),
}
RX = {k: re.compile(v[0], re.I) for k, v in REAGENTS.items()}

# ---------------------------------------------------------------- size vocabulary
SPHERE_WORDS = {
    "nanoparticles", "nanoparticle", "aunps", "aunp", "nps", "np", "particles", "particle",
    "gnps", "gnp", "nanospheres", "nanosphere", "spheres", "sphere", "aunss", "auns",
    "nanocrystals", "nanocrystal", "ncs", "colloid", "colloids", "seeds", "seed", "nss",
    "agnps", "gold", "au",
}
ROD_WORDS = {"nanorods", "nanorod", "nrs", "nr", "aunrs", "aunr", "gnrs", "gnr", "rods", "rod"}
OTHER_SHAPES = {
    "plate": {"nanoplates", "nanoplate", "plates", "nanoprisms", "nanoprism", "prisms", "triangles"},
    "cube": {"nanocubes", "nanocube", "cubes"},
    "star": {"nanostars", "nanostar", "stars"},
    "wire": {"nanowires", "nanowire", "nws", "wires"},
    "cluster": {"nanoclusters", "clusters", "auncs"},
    "shell": {"nanoshells", "shells", "cages", "nanocages"},
}
DIAMETER_MES = {"diameter", "diameters", "size", "sizes", "radius", "radii", ""}
ROD_LENGTH_MES = {"length", "lengths", "long"}
ROD_WIDTH_MES = {"width", "widths", "diameter", "diameters", "wide"}
NUM = re.compile(r"\d+(?:\.\d+)?")


# ---------------------------------------------------------------- unit handling
def to_mmol(amounts, molar_mass):
    """amounts: list of {'value','unit'} -> millimoles, or None if not determinable."""
    vol_l = conc_m = mass_g = mol = None
    for a in amounts or []:
        v, u = a.get("value"), (a.get("unit") or "").strip().lower().replace("μ", "u").replace("µ", "u")
        if v is None:
            continue
        if u == "ml": vol_l = v * 1e-3
        elif u == "ul": vol_l = v * 1e-6
        elif u == "l": vol_l = v
        elif u in ("mm", "mmol/l"): conc_m = v * 1e-3
        elif u in ("um", "umol/l"): conc_m = v * 1e-6
        elif u in ("m", "mol/l"): conc_m = v
        elif u == "mmol": mol = v * 1e-3
        elif u == "umol": mol = v * 1e-6
        elif u == "mol": mol = v
        elif u == "mg": mass_g = v * 1e-3
        elif u == "g": mass_g = v
        elif u in ("mg/ml", "g/l"): conc_m = (v / molar_mass) if molar_mass else None
        elif u in ("wt%", "%") and molar_mass:  # w/v percent, g per 100 mL
            conc_m = v * 10 / molar_mass
    if mol is not None:
        return mol * 1e3
    if mass_g is not None and molar_mass:
        return mass_g / molar_mass * 1e3
    if vol_l is not None and conc_m is not None:
        return vol_l * conc_m * 1e3
    return None


def volume_ml(amounts):
    for a in amounts or []:
        u = (a.get("unit") or "").strip().lower().replace("μ", "u").replace("µ", "u")
        if u == "ml": return a["value"]
        if u == "ul": return a["value"] * 1e-3
        if u == "l": return a["value"] * 1e3
    return None


def celsius(v, unit):
    return v - 273.15 if (unit or "").strip().lower() == "k" else v


def minutes(v, unit):
    u = (unit or "").lower()
    if u.startswith("min"): return v
    if u.startswith("h"): return v * 60
    if u.startswith("s"): return v / 60
    if u.startswith("d"): return v * 1440
    return None


# ---------------------------------------------------------------- route rules
def assign_route(has, seed_flag, tmax):
    """Ordered rules; returns (route, reason) or (None, reason)."""
    if has["eg"] and has["pvp"]:
        return "Polyol", "ethylene glycol + PVP"
    if has["nabh4"] and has["toab"]:
        return "Brust-Schiffrin", "NaBH4 + TOAB"
    if has["ascorbic"] and has["ctab"]:
        return ("Seed-Mediated (rod)" if has["agno3"] else "Seed-Mediated (CTAB)"), "ascorbic acid + CTAB"
    if seed_flag and (has["citrate"] or has["ascorbic"]):
        return "Seed-Mediated (citrate)", "seed-mediated, citrate/ascorbate growth"
    if has["citrate"] and has["nabh4"] and not (has["ctab"] or has["toab"]):
        return "Citrate-NaBH4", "citrate + NaBH4, no surfactant"
    if has["citrate"] and not any(has[k] for k in ("nabh4", "ascorbic", "ctab", "toab", "eg", "pvp")):
        if tmax is not None and tmax >= 70:
            return "Turkevich", "citrate only, heated >= 70 C"
        return None, "citrate only, no hot step recorded"
    return None, "no rule matched"


# ---------------------------------------------------------------- size parsing
def size_mentions(paragraph):
    """Yield (morph_word, measurement, value_nm) from one paragraph's NER tokens."""
    toks = paragraph.get("morphology_ner_tokens") or []
    last_mor, last_mes, last_mes_pos = "", "", -10_000
    i = 0
    while i < len(toks):
        t = toks[i]
        a = t["annotation"]
        if a == "B-MOR":
            last_mor = t["text"].lower()
        elif a in ("B-MES", "I-MES"):
            last_mes = (last_mes + " " + t["text"].lower()).strip() if a == "I-MES" else t["text"].lower()
            last_mes_pos = t["start"]
        elif a == "B-SIZ":
            span = [t["text"]]
            j = i + 1
            while j < len(toks) and toks[j]["annotation"] == "I-SIZ":
                span.append(toks[j]["text"])
                j += 1
            unit = toks[j]["text"] if j < len(toks) and toks[j]["annotation"] == "B-UNT" else ""
            text = " ".join(span)
            nums = [float(x) for x in NUM.findall(text)]
            if nums and unit.strip().lower() == "nm":
                # "13 ± 2" -> 13 ; "10 - 15" -> 12.5 ; "5, 10 and 20" -> each value
                if "±" in text or "+/-" in text or "+-" in text:
                    vals = [nums[0]]
                elif len(nums) == 2 and re.search(r"[-–~]|to", text):
                    vals = [(nums[0] + nums[1]) / 2]
                else:
                    vals = nums
                mes = last_mes if t["start"] - last_mes_pos < 120 else ""
                for v in vals:
                    yield last_mor, mes, v
            i = j
            continue
        i += 1


def shape_of(word):
    if word in SPHERE_WORDS: return "sphere"
    if word in ROD_WORDS: return "rod"
    for k, ws in OTHER_SHAPES.items():
        if word in ws: return k
    return None


# ---------------------------------------------------------------- main extraction
def extract(corpus):
    rows, counts = [], Counter()
    for d in corpus:
        paras = d["paragraphs"]
        recipe = [p for p in paras if p.get("contains_recipe")]
        mats = [m for p in recipe for m in (p.get("materials_and_quantities") or [])]
        names = " | ".join(m.get("material", "") for m in mats)
        has = {k: bool(RX[k].search(names)) for k in REAGENTS}
        if not has["gold"]:
            counts["dropped: no gold precursor in recipe"] += 1
            continue

        # conditions: hottest step and its duration
        steps = []
        for p in recipe:
            for a in p.get("synth_actions") or []:
                c = a.get("conditions") or {}
                t, tm = c.get("temperature"), c.get("time")
                tc = celsius(t["max_value"], t.get("unit")) if t and t.get("max_value") is not None else None
                mn = minutes(tm["max_value"], tm.get("unit")) if tm and tm.get("max_value") is not None else None
                if tc is not None and -20 <= tc <= 400:
                    steps.append((tc, mn))
        tmax = max(s[0] for s in steps) if steps else None
        temp_source = "reported" if steps else None
        if tmax is None:
            words = " ".join((a.get("string", "") + " " + a.get("subject", "")).lower()
                             for p in recipe for a in (p.get("synth_actions") or []))
            if re.search(r"boil|reflux", words):
                tmax, temp_source = 100.0, "inferred from 'boiling'/'reflux'"
        tmin_at_max = None
        if steps:
            hot = [s for s in steps if s[0] == tmax and s[1] is not None]
            tmin_at_max = max(h[1] for h in hot) if hot else None

        seed_flag = any(p.get("seed_mediated") for p in recipe)
        route, reason = assign_route(has, seed_flag, tmax)
        if route is None:
            counts["dropped: " + reason] += 1
            continue

        # molar amounts, from the first recipe paragraph naming gold with a parseable amount
        amt, vol_total = {}, None
        for p in recipe:
            mq = p.get("materials_and_quantities") or []
            gold_here = [to_mmol(m.get("amount"), REAGENTS["gold"][1]) for m in mq if RX["gold"].search(m.get("material", ""))]
            gold_here = [g for g in gold_here if g]
            if not gold_here:
                continue
            amt["gold"] = gold_here[0]
            vols = [volume_ml(m.get("amount")) for m in mq]
            vol_total = sum(v for v in vols if v) or None
            for k in ("citrate", "nabh4", "ascorbic", "ctab", "agno3", "tannic", "naoh"):
                vals = [to_mmol(m.get("amount"), REAGENTS[k][1]) for m in mq if RX[k].search(m.get("material", ""))]
                vals = [v for v in vals if v]
                if vals:
                    amt[k] = vals[0]
            break

        # sizes
        sph, sph_dls, rod_len, rod_wid, shapes = [], [], [], [], Counter()
        for p in paras:
            if not p.get("contains_characterization"):
                continue
            for mor, mes, v in size_mentions(p):
                if not (0.5 <= v <= 500):
                    continue
                sh = shape_of(mor)
                if sh:
                    shapes[sh] += 1
                if "hydrodynamic" in mes:
                    if sh == "sphere":
                        sph_dls.append(v)
                    continue
                if sh == "sphere" and mes in DIAMETER_MES:
                    sph.append(v * 2 if mes.startswith("radi") else v)
                elif sh == "rod":
                    if mes in ROD_LENGTH_MES: rod_len.append(v)
                    elif mes in ROD_WIDTH_MES: rod_wid.append(v)
        dominant = shapes.most_common(1)[0][0] if shapes else None

        # recipe-linked size: a sphere diameter stated inside a recipe paragraph
        # ("13 nm AuNPs were prepared by ..."), which ties the size to the recipe directly
        rec_sz = [v for p in recipe for mor, mes, v in size_mentions(p)
                  if shape_of(mor) == "sphere" and mes in DIAMETER_MES and 1 <= v <= 300]

        row = {
            "doi": d["doi"], "year": d.get("publication_year"), "route": route, "route_rule": reason,
            "seed_flag": seed_flag, "dominant_shape": dominant,
            "temperature_c": tmax, "temperature_source": temp_source, "time_min": tmin_at_max,
            "au_mmol": amt.get("gold"), "recipe_volume_ml": vol_total,
        }
        for k in ("citrate", "nabh4", "ascorbic", "ctab", "agno3", "tannic", "naoh"):
            row[f"has_{k}"] = has[k]
            # 0 when the recipe never names the reagent; missing when named without a usable amount
            if not has[k]:
                row[f"{k}_to_au"] = 0.0
            else:
                row[f"{k}_to_au"] = (amt[k] / amt["gold"]) if (k in amt and "gold" in amt) else None
        row["au_conc_mm"] = (amt["gold"] / vol_total * 1e3) if ("gold" in amt and vol_total) else None
        row["size_nm"] = statistics.median(sph) if sph else None
        row["n_size_values"] = len(sph)
        row["size_spread"] = (max(sph) / min(sph)) if len(sph) >= 2 else None
        row["size_values"] = ";".join(f"{v:g}" for v in sph[:20])
        row["recipe_size_nm"] = statistics.median(rec_sz) if rec_sz else None
        row["recipe_size_distinct"] = len(set(rec_sz))
        row["dls_size_nm"] = statistics.median(sph_dls) if sph_dls else None
        row["rod_length_nm"] = statistics.median(rod_len) if rod_len else None
        row["rod_width_nm"] = statistics.median(rod_wid) if rod_wid else None
        rows.append(row)
        counts[f"kept: {route}"] += 1
    return pd.DataFrame(rows), counts


def main():
    with zipfile.ZipFile(CORPUS_ZIP) as z:
        corpus = json.load(z.open(CORPUS_MEMBER))
    df, counts = extract(corpus)
    df.to_csv(OUT_CSV, index=False)

    summary = dict(sorted(counts.items()))
    summary["papers in corpus"] = len(corpus)
    sized = df[df.size_nm.notna()]
    summary["kept with sphere TEM size"] = int(len(sized))
    summary["kept with rod length and width"] = int((df.rod_length_nm.notna() & df.rod_width_nm.notna()).sum())
    summary["kept with temperature"] = int(df.temperature_c.notna().sum())
    summary["kept with gold amount"] = int(df.au_mmol.notna().sum())
    summary["Turkevich with size and citrate:Au"] = int(((df.route == "Turkevich") & df.size_nm.notna() & df.citrate_to_au.notna()).sum())
    with open(COUNTS_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    rnd = random.Random(42)
    audit = sized.sample(n=min(40, len(sized)), random_state=42)[
        ["doi", "route", "temperature_c", "time_min", "citrate_to_au", "nabh4_to_au", "ascorbic_to_au",
         "size_nm", "size_values"]].copy()
    audit["checked_route_ok"] = ""
    audit["checked_size_ok"] = ""
    audit["checked_conditions_ok"] = ""
    audit["notes"] = ""
    audit.to_csv(AUDIT_CSV, index=False)
    print(json.dumps(summary, indent=2))
    print(df.groupby("route")[["size_nm", "temperature_c", "time_min", "citrate_to_au", "au_conc_mm"]]
            .agg(["count", "median"]).round(2).to_string())


if __name__ == "__main__":
    main()
