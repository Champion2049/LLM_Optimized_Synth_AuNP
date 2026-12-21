"""List the papers for the procedure-detail extraction (DETAILS_PROMPT.md, run_local_details.py).

The size models can describe recipes only through what the first extraction recorded: reagent amounts,
temperature, time, pH and seed size. Several things known to set the size of gold particles were not
asked for: which solution was added to which, how fast, how the mixture was heated and stirred, and, for
seeded growth, how much of the seed suspension went into each growth step. This pass asks for those, for
every paper with at least one sized sphere recipe in a route the features can describe (not "Other" or
"Biogenic"), in both tiers.

Output: details_candidates.jsonl, one line per paper: key, tier, the input text's path relative to this
folder, and a one-line summary of each synthesis already recorded (id, route, seeds, reagents, size).

Usage: python experiments/llm_extraction/build_details_inputs.py   (after verify_extractions.py)
"""

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_judge_candidates import summary  # noqa: E402

OUT_DIRS = {"outputs": "inputs", "synth_outputs": "synth_inputs", "qwen_outputs": "synth_inputs"}
UNDESCRIBED = ("Other", "Biogenic", "Seed-Mediated (CTAB rods)")


def main():
    d = pd.read_csv(f"{HERE}/syntheses_verified.csv")
    d = d[(d.source == "described") & d.tem_diameter_nm.between(1, 300) & (d["shape"].fillna("sphere") == "sphere")
          & ~d.route_rule.isin(UNDESCRIBED)]
    papers = d.drop_duplicates("key")[["key", "tier"]]
    out = []
    for key, tier in papers.itertuples(index=False):
        dirs = ["qwen_outputs"] if tier == "second" else ["synth_outputs", "outputs"]
        out_dir = next(x for x in dirs if os.path.exists(f"{HERE}/{x}/{key}.json"))
        ex = json.load(open(f"{HERE}/{out_dir}/{key}.json", encoding="utf-8-sig"))
        ids = [s.get("id") for s in ex.get("syntheses") or [] if s.get("source", "described") == "described"]
        out.append({"key": key, "tier": tier, "input": f"{OUT_DIRS[out_dir]}/{key}.txt", "synthesis_ids": ids,
                    "syntheses_summary": summary(ex)})
    with open(f"{HERE}/details_candidates.jsonl", "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    lens = [len(open(f"{HERE}/{c['input']}", encoding="utf-8").read()) for c in out]
    print(len(out), "papers:", pd.Series([c["tier"] for c in out]).value_counts().to_dict(),
          f"; input text {min(lens):,} to {max(lens):,} characters")


if __name__ == "__main__":
    main()
