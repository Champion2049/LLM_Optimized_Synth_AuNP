"""Accuracy of 200 extracted values as judged by a language model, on the same sample people are asked to check.

claude-opus-5-6 read each value with its quotation and the passage around it (validation_sheet.xlsx), without being
shown the tier, on 2026-12-23. This is a model's judgement, NOT a check by a person, and is reported as such; the
check by people goes in validation_sheet.xlsx and is scored by score_validation_sheet.py.

"Cannot tell" means the passage does not settle it: for a size, mostly that it is stated without saying how it was
measured, so it could be a nominal size.   python experiments/llm_extraction/model_review.py
"""

import json
import os

from score_validation_sheet import share

HERE = os.path.dirname(os.path.abspath(__file__))
WRONG = {52: "platinum-gold particle, not gold", 86: "drug-loaded, polymer-coated particle", 95: "from the synthesis without borohydride",
         157: "silver particle", 168: "silver particle of the same paper", 169: "oil-bath temperature of a refluxing aqueous solution",
         192: "mass of fungus the extract was made from"}
NO_METHOD = "size stated without a measurement method"
CANNOT_TELL = {**{i: NO_METHOD for i in (6, 7, 16, 37, 50, 63, 80, 83, 87, 92, 122, 127, 128, 134, 140, 145, 172, 189, 197)},
               20: "photochemical variant of a thermal synthesis", 44: "size after repeated growth steps", 57: "may be the whole hybrid particle",
               85: "seed step or growth step", 130: "growth triggered by an added ion", 158: "one end of a stated range"}

if __name__ == "__main__":
    key = json.load(open(os.path.join(HERE, "validation_sheet_key.json"), encoding="utf-8"))
    answer = ["Wrong" if i in WRONG else "Cannot tell" if i in CANNOT_TELL else "Correct" for i in range(1, len(key) + 1)]
    out = {"judged_by": "claude-opus-5-6 (language model), not a person", "date": "2026-12-23", "rows": len(key)}
    for tier in ("main", "second"):
        got = [(k["kind"], a) for k, a in zip(key, answer) if k["tier"] == tier]
        out[tier] = {"all": share([a for _, a in got]),
                     **{q: share([a for p, a in got if p == q]) for q in ("size", "temperature", "time", "reagent amount")}}
    out["wrong"] = {str(i): {"key": key[i - 1]["key"], "tier": key[i - 1]["tier"], "why": w} for i, w in WRONG.items()}
    out["cannot_tell"] = {str(i): {"key": key[i - 1]["key"], "tier": key[i - 1]["tier"], "why": w} for i, w in sorted(CANNOT_TELL.items())}
    json.dump(out, open(os.path.join(HERE, "model_review.json"), "w"), indent=1)
    print(json.dumps({t: out[t] for t in ("main", "second")}), {k: (v["tier"], v["key"]) for k, v in out["wrong"].items()})
