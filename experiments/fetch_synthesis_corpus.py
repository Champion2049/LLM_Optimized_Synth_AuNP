"""Fetch open-access full texts of gold-nanoparticle synthesis papers from Europe PMC.

The first curated set (Section 6.4) came from the text-mined corpus, and only 121 of those
papers had an open-access full text. This widens the net: it searches Europe PMC directly for
open-access papers with full text that name gold nanoparticles or nanorods in the title or
abstract together with a gold precursor, and saves their JATS XML to
experiments/fulltext_synth/<PMCID>.xml.

A paper is marked a candidate only if its text names a gold precursor, a recognised reducing
agent or surfactant, and a nanometre size, so extraction effort goes to papers that can yield a
recipe-and-size pair.

Usage: python experiments/fetch_synthesis_corpus.py
Writes experiments/synthesis_index.csv.
"""

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
OUTDIR = "experiments/fulltext_synth"
INDEX = "experiments/synthesis_index.csv"
HEADERS = {"User-Agent": "aunp-synthesis-research-script/1.0"}
QUERY = ('(TITLE_ABS:"gold nanoparticle" OR TITLE_ABS:"gold nanoparticles" OR TITLE_ABS:"AuNP" '
         'OR TITLE_ABS:"AuNPs" OR TITLE_ABS:"gold nanorod" OR TITLE_ABS:"gold nanorods" '
         'OR TITLE_ABS:"gold nanospheres") '
         'AND ("HAuCl4" OR "chloroauric acid" OR "tetrachloroauric" OR "gold(III) chloride" '
         'OR "hydrogen tetrachloroaurate") AND OPEN_ACCESS:y AND HAS_FT:y')

PRECURSOR = re.compile(r"HAuCl|chloroauric|tetrachloroaur|gold\(III\)|AuCl4", re.I)
REAGENT = re.compile(r"citrate|borohydride|NaBH4|ascorbic|CTAB|cetyltrimethyl|tannic|"
                     r"polyvinylpyrrolidone|PVP|ethylene glycol|oleylamine", re.I)
SIZE = re.compile(r"\d+(?:\.\d+)?\s*(?:±\s*\d+(?:\.\d+)?\s*)?nm", re.I)

# The search matches thousands of papers; extraction, not fetching, is the binding cost, so we
# fetch a seeded random sample. Papers already extracted into llm_extraction/outputs are skipped.
MAX_FETCH = 1200
SEED = 0
DONE_DIR = "experiments/llm_extraction/outputs"


def already_extracted():
    done = set()
    for name in os.listdir(DONE_DIR) if os.path.isdir(DONE_DIR) else []:
        done.add(os.path.splitext(name)[0].replace("_", "/").lower())
    return done


def get(url, timeout=60, **kw):
    """GET with backoff. Europe PMC answers 503 (and stops answering at all) when a client
    pushes too hard, so throttling responses back off far harder than ordinary failures."""
    for attempt in range(5):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404, 410):
                return None  # no full text for this record; retrying cannot change that
            if r.status_code in (429, 503):
                time.sleep(15 * (attempt + 1))
                continue
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    return None


def search_all():
    hits, cursor = [], "*"
    while True:
        r = get(f"{API}/search", params={"query": QUERY, "format": "json", "pageSize": 1000,
                                         "cursorMark": cursor, "resultType": "lite"}, timeout=90)
        if r is None:
            # A failed first page would otherwise look like an empty result set.
            raise SystemExit(f"Europe PMC search failed after {len(hits)} hits; nothing written.")
        j = r.json()
        res = j.get("resultList", {}).get("result", [])
        hits += [{"pmcid": h.get("pmcid"), "doi": h.get("doi"), "year": h.get("pubYear"),
                  "title": h.get("title")} for h in res if h.get("pmcid")]
        nxt = j.get("nextCursorMark")
        if not res or nxt == cursor:
            break
        cursor = nxt
    return hits


def fetch(h):
    path = os.path.join(OUTDIR, h["pmcid"] + ".xml")
    if not os.path.exists(path):
        r = get(f"{API}/{h['pmcid']}/fullTextXML")
        if r is None or not r.text.lstrip().startswith("<"):
            return {**h, "saved": False, "candidate": False}
        with open(path, "w", encoding="utf-8") as f:
            f.write(r.text)
    time.sleep(0.2)  # be a polite client: Europe PMC throttles bursts
    text = re.sub(r"<[^>]+>", " ", open(path, encoding="utf-8").read())
    ok = bool(PRECURSOR.search(text) and REAGENT.search(text) and SIZE.search(text))
    return {**h, "saved": True, "candidate": ok}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    hits = list({h["pmcid"]: h for h in search_all()}.values())  # cursor pages can repeat
    done = already_extracted()
    hits = [h for h in hits if str(h.get("doi") or "").lower() not in done]
    print(len(hits), "search hits with a PMCID, not already extracted", flush=True)
    if len(hits) > MAX_FETCH:
        hits = list(pd.Series(hits).sample(MAX_FETCH, random_state=SEED))
        print("sampled", len(hits), f"(seed {SEED})", flush=True)
    rows = []
    with ThreadPoolExecutor(6) as ex:
        for i, f in enumerate(as_completed([ex.submit(fetch, h) for h in hits]), 1):
            rows.append(f.result())
            if i % 100 == 0 or i == len(hits):
                df = pd.DataFrame(rows)
                df.to_csv(INDEX, index=False)
                print(f"{i}/{len(hits)} processed; {int(df.saved.sum())} saved; "
                      f"{int(df.candidate.sum())} look like recipes", flush=True)


if __name__ == "__main__":
    main()
