"""Prepare drug-loading extraction inputs from the Europe PMC drug-loading corpus.

For each candidate paper (one whose text reports a loading percentage near a loading term, per
experiments/drug_loading_index.csv), keep verbatim:
  1. every sentence that mentions loading/encapsulation, or particle size, zeta potential,
     coating or feed ratio (results are where loading values usually are), then
  2. the methods paragraphs about drug loading or conjugation,
capped at MAX_CHARS. Output: experiments/llm_extraction/drug_inputs/<PMCID>.txt

Usage: python experiments/llm_extraction/prepare_drug_inputs.py
"""

import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from prepare_inputs import ET, SENT, sections, text_of  # noqa: E402  (defusedxml parser, sentence splitter)

INDEX = "experiments/drug_loading_index.csv"
FULLTEXT = "experiments/fulltext_drug"
OUT = "experiments/llm_extraction/drug_inputs"
MAX_CHARS = 10_000

LOAD = re.compile(r"load|encapsulat|entrap|conjugat|feed|DLC|DLE|\bEE\b", re.I)
PARTICLE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:±\s*\d+(?:\.\d+)?\s*)?nm\b|zeta|ζ|hydrodynamic|PEG|coat", re.I)
METHOD_TITLE = re.compile(r"load|conjugat|encapsulat|prepar|synthe|method|experiment", re.I)
SKIP_TITLE = re.compile(r"reference|acknowledg|author|funding|conflict|abbreviation", re.I)


def build(path):
    root = ET.parse(path).getroot()
    # Loading values are often only in tables or figure captions: keep those that mention
    # loading, verbatim, with table cells joined by " | " and rows by newlines.
    extras = []
    for el in root.iter():
        if el.tag == "table-wrap":
            parts = [text_of(c) for c in el.iter() if c.tag in ("label", "caption")]
            for tr in el.iter("tr"):
                parts.append(" | ".join(text_of(c) for c in tr if c.tag in ("td", "th")))
            block = "\n".join(x for x in parts if x)
        elif el.tag == "fig":
            block = " ".join(text_of(c) for c in el if c.tag in ("label", "caption"))
        else:
            continue
        if LOAD.search(block) and re.search(r"\d", block):
            extras.append(block)
    for tag in ("fig", "table-wrap", "ref-list", "fn-group", "ack"):
        for parent in root.iter():
            for child in list(parent):
                if child.tag == tag:
                    parent.remove(child)
    load_sents, methods = [], []
    for title, paras in sections(root):
        if SKIP_TITLE.search(title):
            continue
        for p in paras:
            for s in SENT.split(p):
                if LOAD.search(s) and re.search(r"\d", s):
                    load_sents.append(s)
                elif PARTICLE.search(s) and len(load_sents) < 400:
                    load_sents.append(s)
        if METHOD_TITLE.search(title) and any(LOAD.search(p) for p in paras):
            methods.append(f"## {title}\n" + "\n".join(p for p in paras if LOAD.search(p)))
    seen, uniq = set(), []
    for s in load_sents:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    text = ""
    if extras:
        text += "## Tables and figure captions mentioning loading\n" + "\n\n".join(extras) + "\n\n"
    text += "## Sentences about loading, size, charge or coating\n" + "\n".join(uniq)
    text += "\n\n" + "\n\n".join(methods)
    return text[:MAX_CHARS]


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = pd.read_csv(INDEX)
    idx = idx[idx.saved & idx.candidate]
    n = 0
    for r in idx.itertuples():
        path = os.path.join(FULLTEXT, f"{r.pmcid}.xml")
        try:
            txt = build(path)
        except Exception:  # noqa: BLE001 - a malformed file is skipped, not fatal
            continue
        with open(os.path.join(OUT, f"{r.pmcid}.txt"), "w", encoding="utf-8") as f:
            f.write(f"DOI: {r.doi}\nPMCID: {r.pmcid}\n\n{txt}\n")
        n += 1
    print(n, "drug-loading inputs written")


if __name__ == "__main__":
    main()
