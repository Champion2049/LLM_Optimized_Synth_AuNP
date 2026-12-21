"""Agreement between two extractors on the same papers.

The first curated set was extracted with one language model (outputs in synth_outputs/); 18 of
its papers were extracted again, independently, by a different model run through opencode
(outputs in agreement_opencode/). Both are scored with the verifier's own rules, and their
verified values are compared field by field within each paper.

Usage: python experiments/llm_extraction/compare_extractors.py   (writes extractor_agreement.json)
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import verify_extractions as V  # noqa: E402

HERE = "experiments/llm_extraction"
A, SRC = f"{HERE}/synth_outputs", f"{HERE}/synth_inputs"
B = os.environ.get("SECOND_EXTRACTOR_DIR", f"{HERE}/agreement_opencode")  # e.g. agreement_local
OUT = os.environ.get("AGREEMENT_OUT", f"{HERE}/extractor_agreement.json")
FIELDS = {"tem": "TEM diameter", "T": "temperature", "t": "time", "pH": "pH"}


def records(out_dir, keys):
    V.stats.clear()
    rows = []
    for k in keys:
        src = V.norm(open(f"{SRC}/{k}.txt", encoding="utf-8").read())
        ex = json.load(open(f"{out_dir}/{k}.json", encoding="utf-8-sig"))
        for s in ex.get("syntheses") or []:
            pr = s.get("product") or {}
            names = [r.get("name") or "" for r in s.get("reagents") or []]
            # Seeded growth adds gold to seeds; a seed link on a step with no gold reagent is a
            # coating or ligand exchange of existing particles, not growth.
            adds_gold = any(r.get("role") == "gold" for r in s.get("reagents") or [])
            seeded = adds_gold and (bool(s.get("uses_seed_from")) or any(r.get("role") == "seed" for r in s.get("reagents") or []))
            temp = V.field(s.get("temperature_C"), src, "temperature")
            rows.append({"key": k, "llm_route": s.get("route"),
                         "rule_route": V.route_rule(names, seeded, pr.get("shape"), temp, s.get("route")),
                         "T": temp, "t": V.field(s.get("time_min"), src, "time"),
                         "pH": V.field(s.get("pH"), src, "pH"),
                         "tem": V.field(pr.get("tem_diameter_nm"), src, "size")})
            for rg in s.get("reagents") or []:
                V.reagent_parts(rg, src)
    rep = sum(v for kk, v in V.stats.items() if kk.endswith(": reported"))
    ver = sum(v for kk, v in V.stats.items() if kk.endswith(": verified"))
    return rows, rep, ver


def main():
    keys = sorted(os.path.splitext(n)[0] for n in os.listdir(B) if n.endswith(".json"))
    a, ra, va = records(A, keys)
    b, rb, vb = records(B, keys)
    res = {"papers": len(keys),
           "first_extractor": {"syntheses": len(a), "values_reported": ra, "values_verified": va},
           "second_extractor": {"syntheses": len(b), "values_reported": rb, "values_verified": vb},
           "fields": {}}
    for f, name in FIELDS.items():
        agree = na = nb = 0
        for k in keys:
            ca = Counter(round(r[f], 2) for r in a if r["key"] == k and r[f] is not None)
            cb = Counter(round(r[f], 2) for r in b if r["key"] == k and r[f] is not None)
            agree += sum((ca & cb).values()); na += sum(ca.values()); nb += sum(cb.values())
        res["fields"][name] = {"first": na, "second": nb, "same_value": agree}
    for col in ("llm_route", "rule_route"):
        ma = {(r["key"], r["tem"]): r[col] for r in a if r["tem"]}
        mb = {(r["key"], r["tem"]): r[col] for r in b if r["tem"]}
        common = set(ma) & set(mb)
        res[f"{col}_agreement_on_matched_sized_syntheses"] = [sum(ma[c] == mb[c] for c in common), len(common)]
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
