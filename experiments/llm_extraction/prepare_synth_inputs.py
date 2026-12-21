"""Prepare extraction inputs from the wider Europe PMC synthesis corpus.

Same excerpting rules as prepare_inputs.py (verbatim methods sections plus any sentence that
reports a size, a reagent or a characterization value), but reading the PMCID-keyed XML in
experiments/fulltext_synth/ selected by experiments/synthesis_index.csv, and writing
experiments/llm_extraction/synth_inputs/<PMCID>.txt.

Papers already extracted into outputs/ (keyed by DOI) are skipped, so the two curated sets do
not overlap.

Also writes synth_queue.txt: the input keys ordered by how likely the excerpt is to yield a
complete recipe-and-size record (an electron-microscopy size, a gold amount, a temperature, a
time), so a long extraction run does the most useful papers first.

Usage: python experiments/llm_extraction/prepare_synth_inputs.py [--max-chars N] [--keep-started]
  --max-chars    excerpt length cap (default 20,000; the first 252 papers used 12,000, which cut
                 about one excerpt in five short of its characterization results)
  --keep-started leave alone any input that already has an output or sits in an assigned batch
                 file, so a longer excerpt never changes the text a finished extraction quoted
"""

import argparse
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import prepare_inputs  # noqa: E402
from prepare_inputs import build  # noqa: E402  (verbatim JATS excerpting, defusedxml parser)

INDEX = "experiments/synthesis_index.csv"
FULLTEXT = "experiments/fulltext_synth"
OUT = "experiments/llm_extraction/synth_inputs"
DONE = "experiments/llm_extraction/outputs"
QUEUE = "experiments/llm_extraction/synth_queue.txt"
SIGNALS = [  # (weight, pattern)
    (3, re.compile(r"(TEM|transmission electron|SEM)[^.]{0,120}?\d+(\.\d+)?\s*(±\s*\d+(\.\d+)?\s*)?nm", re.I)),
    (2, re.compile(r"(HAuCl|chloroauric|tetrachloroaur)[^.]{0,80}?\d+(\.\d+)?\s*(mM|M\b|mmol|µmol|μmol|mg|mL|µL|μL|wt)", re.I)),
    (1, re.compile(r"\d+\s*°\s*C|boil|reflux", re.I)),
    (1, re.compile(r"\d+\s*(min|h)\b", re.I)),
]


def priority(text):
    return sum(w for w, rx in SIGNALS if rx.search(text))


def already_extracted():
    if not os.path.isdir(DONE):
        return set()
    return {os.path.splitext(n)[0].replace("_", "/").lower() for n in os.listdir(DONE)}


def started_keys():
    keys = {os.path.splitext(n)[0] for n in os.listdir("experiments/llm_extraction/synth_outputs")}
    for f in glob.glob("experiments/llm_extraction/synth_batches/*"):
        keys |= {os.path.splitext(l.strip())[0] for l in open(f, encoding="utf-8") if l.strip()}
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=20_000)
    ap.add_argument("--keep-started", action="store_true")
    a = ap.parse_args()
    prepare_inputs.MAX_CHARS = a.max_chars  # build() reads the module constant at call time
    keep = started_keys() if a.keep_started else set()
    os.makedirs(OUT, exist_ok=True)
    done = already_extracted()
    idx = pd.read_csv(INDEX)
    idx = idx[idx.saved & idx.candidate]
    written = skipped = 0
    scores = {}
    for r in idx.itertuples():
        if str(getattr(r, "doi", "") or "").lower() in done:
            skipped += 1
            continue
        path = os.path.join(FULLTEXT, f"{r.pmcid}.xml")
        try:
            text = build(path)
        except Exception:  # noqa: BLE001 - a malformed file is skipped, not fatal
            continue
        if not text or len(text) < 500:
            continue
        if r.pmcid not in keep:
            with open(os.path.join(OUT, f"{r.pmcid}.txt"), "w", encoding="utf-8") as f:
                f.write(f"DOI: {r.doi}\nPMCID: {r.pmcid}\n\n{text}\n")
        scores[r.pmcid] = priority(text)
        written += 1
    order = sorted(scores, key=lambda k: (-scores[k], k))
    with open(QUEUE, "w", encoding="utf-8") as f:
        f.write("\n".join(f"{k}\t{scores[k]}" for k in order) + "\n")
    print(written, "synthesis inputs written;", skipped, "skipped as already extracted")
    print("priority counts:", pd.Series(scores).value_counts().sort_index(ascending=False).to_dict())


if __name__ == "__main__":
    main()
