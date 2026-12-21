"""List every verified particle size, temperature and time in a local model's extractions for the
second-pass check (run_local_judge.py).

Each candidate carries the evidence span, ~900 characters of text on each side, and a one-line
summary of every gold synthesis recorded for the paper, so the checker can tell seeds from grown
particles. Papers that also have a reference extraction (the agreement-test set) carry the
reference sizes, so the check itself can be scored.

Usage: python experiments/llm_extraction/build_judge_candidates.py   (writes judge_candidates.jsonl)
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_extractions as V  # noqa: E402

HERE = "experiments/llm_extraction"
SOURCES = [f"{HERE}/qwen_outputs", f"{HERE}/agreement_qwen32b"]  # model outputs to check
REFERENCE = f"{HERE}/synth_outputs"  # Claude Sonnet extractions, for the scored test papers
WINDOW = 900


def sizes(ex, src):
    for s in ex.get("syntheses") or []:
        t = (s.get("product") or {}).get("tem_diameter_nm")
        v = V.field(t, src, "size")
        if v is not None:
            yield s, v, V.norm(t.get("evidence") if isinstance(t, dict) else "")


def step_values(ex, src):
    for s in ex.get("syntheses") or []:
        for kind, key in (("temperature", "temperature_C"), ("time", "time_min")):
            t = s.get(key)
            v = V.field(t, src, kind)
            if v is not None:
                yield kind, s, v, V.norm(t.get("evidence") if isinstance(t, dict) else "")


def summary(ex):
    lines = []
    for s in ex.get("syntheses") or []:
        names = ", ".join(r.get("name") or "?" for r in s.get("reagents") or [])
        pr = s.get("product") or {}
        t = pr.get("tem_diameter_nm")
        size = t.get("value") if isinstance(t, dict) else t
        lines.append(f"{s.get('id')}: route={s.get('route')}; shape={pr.get('shape')}; seeds from={s.get('uses_seed_from')}; "
                     f"reagents: {names}; recorded size={size}")
    return "\n".join(lines)


def main():
    out = []
    for d in SOURCES:
        test = d.endswith("agreement_qwen32b")
        for f in sorted(glob.glob(f"{d}/*.json")):
            key = os.path.basename(f)[:-5]
            src = V.norm(open(f"{HERE}/synth_inputs/{key}.txt", encoding="utf-8").read())
            ex = json.load(open(f, encoding="utf-8-sig"))
            ref = None
            if test and os.path.exists(f"{REFERENCE}/{key}.json"):
                ref = [v for _, v, _ in sizes(json.load(open(f"{REFERENCE}/{key}.json", encoding="utf-8-sig")), src)]
            summ = summary(ex)
            tag = "test" if test else "main"
            vals = [("size", s, v, ev) for s, v, ev in sizes(ex, src)] + list(step_values(ex, src))
            for i, (kind, s, v, ev) in enumerate(vals):
                at = src.find(ev)
                out.append({"id": f"{tag}|{key}|{s.get('id')}|{kind}|{i}", "kind": kind, "key": key, "test": test,
                            "synthesis_id": s.get("id"), "value": v, "evidence": ev,
                            "context": src[max(0, at - WINDOW): at + len(ev) + WINDOW],
                            "syntheses_summary": summ, "reference_sizes": ref if kind == "size" else None})
    with open(f"{HERE}/judge_candidates.jsonl", "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(out), "values:", dict(Counter(c["kind"] for c in out)), ";", sum(c["test"] for c in out), "from the test papers")


if __name__ == "__main__":
    main()
