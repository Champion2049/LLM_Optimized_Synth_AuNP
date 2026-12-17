"""Prepare extraction inputs from the wider Europe PMC synthesis corpus.

Same excerpting rules as prepare_inputs.py (verbatim methods sections plus any sentence that
reports a size, a reagent or a characterization value), but reading the PMCID-keyed XML in
experiments/fulltext_synth/ selected by experiments/synthesis_index.csv, and writing
experiments/llm_extraction/synth_inputs/<PMCID>.txt.

Papers already extracted into outputs/ (keyed by DOI) are skipped, so the two curated sets do
not overlap.

Usage: python experiments/llm_extraction/prepare_synth_inputs.py
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_inputs import build  # noqa: E402  (verbatim JATS excerpting, defusedxml parser)

INDEX = "experiments/synthesis_index.csv"
FULLTEXT = "experiments/fulltext_synth"
OUT = "experiments/llm_extraction/synth_inputs"
DONE = "experiments/llm_extraction/outputs"


def already_extracted():
    if not os.path.isdir(DONE):
        return set()
    return {os.path.splitext(n)[0].replace("_", "/").lower() for n in os.listdir(DONE)}


def main():
    os.makedirs(OUT, exist_ok=True)
    done = already_extracted()
    idx = pd.read_csv(INDEX)
    idx = idx[idx.saved & idx.candidate]
    written = skipped = 0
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
        with open(os.path.join(OUT, f"{r.pmcid}.txt"), "w", encoding="utf-8") as f:
            f.write(f"DOI: {r.doi}\nPMCID: {r.pmcid}\n\n{text}\n")
        written += 1
    print(written, "synthesis inputs written;", skipped, "skipped as already extracted")


if __name__ == "__main__":
    main()
