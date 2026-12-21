"""Procedure-detail extraction with a self-hosted model (vLLM, Ollama or LM Studio; OpenAI-compatible API).

One request per paper: DETAILS_PROMPT.md as the system prompt, then the syntheses already recorded for the
paper and its text. The model reasons first unless --no-think. Quotations not found in the text are sent back
once for repair; anything still unverifiable is dropped later by verify_details.py.

Input:  details_candidates.jsonl (build_details_inputs.py) and the input texts it points to.
Output: one JSON per paper in --out-dir (default details_outputs/); a re-run skips papers already done.

Usage: python run_local_details.py --model Qwen/Qwen3-32B-AWQ --base-url http://localhost:8000/v1 --workers 16
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_local_extraction import bad_evidence, chat  # noqa: E402

PROMPT = open(os.path.join(HERE, "DETAILS_PROMPT.md"), encoding="utf-8").read()


def parse(reply, ids):
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    i, j = reply.find("{"), reply.rfind("}")
    if i < 0 or j < i:
        raise ValueError("no JSON object in reply")
    obj = json.loads(reply[i:j + 1])
    syn = obj.get("syntheses")
    if not isinstance(syn, list) or not syn:
        raise ValueError("missing syntheses list")
    if not {str(s.get("id")) for s in syn if isinstance(s, dict)} & {str(x) for x in ids}:
        raise ValueError("no recorded synthesis id in reply")
    return obj


def run(c, a):
    path = os.path.join(a.out_dir, c["key"] + ".json")
    if os.path.exists(path):
        return c["key"], "done before"
    text = open(os.path.join(HERE, c["input"]), encoding="utf-8").read()
    user = (f"Syntheses already recorded (ids to use):\n{c['syntheses_summary']}\n\n"
            f"Paper text:\n\"\"\"\n{text}\n\"\"\"")
    err = ""
    for suffix, max_tokens in ((a.suffix, a.max_tokens), ("\n\n/no_think", 3000)):
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": user + suffix}]
        try:
            reply = chat(a.base_url, a.model, messages, a.timeout, max_tokens)
            obj = parse(reply, c["synthesis_ids"])
            bad = bad_evidence(obj, text)
            if bad:  # one repair round for quotations that are not verbatim
                messages += [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
                             {"role": "user", "content": "These evidence strings are not verbatim in the text. Copy "
                              "them exactly, or set the field to null. Reply with the full JSON again.\n"
                              + "\n".join(f"- {b}" for b in bad[:20]) + "\n\n/no_think"}]
                try:
                    obj = parse(chat(a.base_url, a.model, messages, a.timeout, 3000), c["synthesis_ids"])
                except Exception:
                    pass  # keep the first answer; verify_details.py drops what does not check out
            obj.update({"key": c["key"], "tier": c["tier"], "model": a.model})
            with open(path, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=1)
            return c["key"], "ok"
        except Exception as e:  # malformed reply, token limit or server hiccup
            err = str(e)[:200]
    return c["key"], "failed: " + err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--candidates", default=os.path.join(HERE, "details_candidates.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "details_outputs"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--max-tokens", type=int, default=7000, help="room for reasoning plus the answer")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-think", action="store_true")
    a = ap.parse_args()
    a.suffix = "\n\n/no_think" if a.no_think else ""
    os.makedirs(a.out_dir, exist_ok=True)
    cands = [json.loads(l) for l in open(a.candidates, encoding="utf-8") if l.strip()]
    todo = [c for c in cands if not os.path.exists(os.path.join(a.out_dir, c["key"] + ".json"))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} of {len(cands)} papers to do with {a.model}", flush=True)
    t0, failed = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (key, status) in enumerate(ex.map(lambda c: run(c, a), todo), 1):
            failed += status.startswith("failed")
            if status.startswith("failed"):
                print(key, status, flush=True)
            if i % 25 == 0 or i == len(todo):
                el = (time.time() - t0) / 60
                print(f"[{i}/{len(todo)}] {failed} failed, {el:.1f} min, ~{el / i * (len(todo) - i):.0f} min left", flush=True)


if __name__ == "__main__":
    sys.exit(main())
