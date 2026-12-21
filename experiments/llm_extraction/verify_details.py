"""Verify the procedure-detail extractions (run_local_details.py) against the paper text.

Same rule as verify_extractions.py: a field is kept only if its quotation occurs in the text after whitespace is
normalised, and the quotation states the value. For numbers that means the number is in the quotation (seed
volumes also with a matching unit). For categories it means the quotation contains a word that names the
category, from the fixed lists below; "the citrate was added rapidly" supports addition_speed = rapid, a
quotation that does not mention speed at all does not.

Output: synthesis_details_verified.csv (one row per paper and synthesis id) and details_summary.json.

Usage: python experiments/llm_extraction/verify_details.py
"""

import glob
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_extractions as V  # noqa: E402

ADD = r"add|inject|pour|introduc|transfer|mix|drop|combin|deliver"
CATEGORY_WORDS = {
    "addition_order": {"reductant_into_gold": ADD, "gold_into_reductant": ADD, "premixed_then_heated": ADD + r"|heat|boil",
                       "seeds_into_growth_solution": r"seed", "growth_reagents_into_seeds": r"seed", "other": ADD},
    "addition_speed": {"rapid": r"rapid|quick|fast|at once|swift|immediate|one shot|single shot|in one portion|burst",
                       "dropwise": r"drop", "controlled_rate": r"rate|pump|syringe|slow|per min|/\s*min|min\s*[−\-–]1|over \d|during \d"},
    "heating_method": {"hotplate": r"hot\s*-?\s*plate|heating plate|heating magnetic|magnetic (?:heating|hot)|stirrer.{0,20}heat|heat.{0,30}stirrer",
                       "oil_bath": r"oil[\s-]*bath", "water_bath": r"water[\s-]*bath", "heating_mantle": r"mantle",
                       "microwave": r"microwave", "autoclave": r"autoclave|hydrothermal|solvothermal|teflon",
                       "room_temperature": r"room temperature|\bRT\b|ambient|r\.t\.", "ice_bath": r"\bice\b|ice[\s-]*(?:cold|bath|water)",
                       "light": r"\blight|\bUV\b|ultraviolet|irradiat|sunlight|\blamp", "ultrasound": r"sonic|sonicat|ultrason",
                       "other": r"heat|warm|bath|temperature"},
    "stirring": {"vigorous": r"vigor|vigour|rapid|strong|intense|fast|high[\s-]speed|violent",
                 "moderate": r"moderate|medium|constant|continuous", "gentle": r"gentl|slow|mild|low[\s-]speed",
                 "none": r"without stirring|undisturbed|no stirring|unstirred|stand|static|not stirred"},
}
BOOLEAN_WORDS = {"reflux": r"reflux|condenser", "glassware_aqua_regia": r"aqua\s*regia"}
WORD_NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
WORD_NUMBERS.update({"twice": 2, "thrice": 3, "once": 1})
stats = Counter()


def text_of(key):
    for d in ("synth_inputs", "inputs"):
        p = f"{HERE}/{d}/{key}.txt"
        if os.path.exists(p):
            return V.norm(open(p, encoding="utf-8").read())
    return None


def quoted(field, src):
    """(value, normalised evidence) if the evidence is verbatim in the text, else (None, None)."""
    if not isinstance(field, dict) or field.get("value") is None:
        return None, None
    ev = V.norm(field.get("evidence") or "")
    if not ev or ev not in src:
        return None, None
    return field["value"], ev


def check_field(name, field, src):
    if not isinstance(field, dict) or field.get("value") is None:
        return None
    stats[f"{name}: reported"] += 1
    value, ev = quoted(field, src)
    if value is None:
        stats[f"{name}: evidence not in text"] += 1
        return None
    ok = None
    if name in CATEGORY_WORDS:
        rx = CATEGORY_WORDS[name].get(str(value))
        ok = value if rx and re.search(rx, ev, re.I) else None
    elif name in BOOLEAN_WORDS:
        ok = True if value is True and re.search(BOOLEAN_WORDS[name], ev, re.I) else None
    elif name in ("seed_volume_added_mL", "seed_solution_volume_mL"):
        ok = V.check_amount(value, ev, src, "vol")
    elif name == "growth_repeats":
        try:
            n = int(float(value))
        except (TypeError, ValueError):
            n = None
        words = [WORD_NUMBERS[w] for w in re.findall(r"[a-z]+", ev.lower()) if w in WORD_NUMBERS]
        ok = n if n and (str(n) in re.findall(r"\d+", ev) or n in words) and re.search(r"repeat|cycle|times|step|round|iterat", ev, re.I) else None
    else:  # stirring_rpm, pH
        ok = V.check(value, ev, src, name)
    stats[f"{name}: {'verified' if ok is not None else 'value not stated in evidence'}"] += 1
    return ok


FIELDS = list(CATEGORY_WORDS) + list(BOOLEAN_WORDS) + ["stirring_rpm", "pH", "seed_volume_added_mL",
                                                       "seed_solution_volume_mL", "growth_repeats"]


def main():
    rows = []
    for f in sorted(glob.glob(f"{HERE}/details_outputs/*.json")):
        key = os.path.basename(f)[:-5]
        src = text_of(key)
        if src is None:
            stats["output without input"] += 1
            continue
        ex = json.load(open(f, encoding="utf-8-sig"))
        stats["papers"] += 1
        for s in ex.get("syntheses") or []:
            if not isinstance(s, dict) or s.get("id") is None:
                continue
            row = {"key": key, "id": str(s["id"])}
            for name in FIELDS:
                row[name] = check_field(name, s.get(name), src)
            rows.append(row)
    df = pd.DataFrame(rows, columns=["key", "id"] + FIELDS)
    df.to_csv(f"{HERE}/synthesis_details_verified.csv", index=False)
    summary = dict(sorted(stats.items()))
    summary["syntheses"] = len(df)
    summary["coverage"] = {c: round(float(df[c].notna().mean()), 3) for c in FIELDS} if len(df) else {}
    json.dump(summary, open(f"{HERE}/details_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
