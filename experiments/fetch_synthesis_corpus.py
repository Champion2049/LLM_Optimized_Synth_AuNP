"""Fetch open-access full texts of gold-nanoparticle synthesis papers from Europe PMC.

The first curated set (Section 6.4) came from the text-mined corpus, and only 121 of those
papers had an open-access full text. This widens the net: it searches Europe PMC directly for
open-access papers with full text that name gold nanoparticles or nanorods in the title or
abstract together with a gold precursor, and saves their JATS XML to
experiments/fulltext_synth/<PMCID>.xml.

Full texts are downloaded from NCBI's efetch service in batches of 100 (the same JATS XML that
Europe PMC serves one paper at a time, often taking 30-50 s per request). Articles whose
publisher restricts redistribution come back without a <body> and are not saved. The search
hits are cached in experiments/synthesis_hits.json so a rerun does not repeat the search.

A paper is marked a candidate only if its text names a gold precursor, a recognised reducing
agent or surfactant, and a nanometre size, so extraction effort goes to papers that can yield a
recipe-and-size pair.

Usage: python experiments/fetch_synthesis_corpus.py [max_fetch]
Writes experiments/synthesis_index.csv, merged with any rows already there, so a larger
second run extends the corpus instead of replacing it.
"""

import os
import re
import sys
import time

import json

import pandas as pd
import requests

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
OUTDIR = "experiments/fulltext_synth"
INDEX = "experiments/synthesis_index.csv"
HITS = "experiments/synthesis_hits.json"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
HEADERS = {"User-Agent": "aunp-synthesis-research-script/1.0"}
ARTICLE = re.compile(r"<article[\s>].*?</article>", re.S)
PMC_ID = re.compile(r'<article-id pub-id-type="(?:pmc|pmcid)">(?:PMC)?(\d+)</article-id>')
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


def is_candidate(path):
    text = re.sub(r"<[^>]+>", " ", open(path, encoding="utf-8").read())
    return bool(PRECURSOR.search(text) and REAGENT.search(text) and SIZE.search(text))


def efetch_batch(batch):
    """Download up to 100 PMC articles in one request and save those with a full-text body."""
    ids = ",".join(h["pmcid"].replace("PMC", "") for h in batch)
    for attempt in range(5):
        try:
            r = requests.post(EFETCH, data={"db": "pmc", "id": ids,
                                            "tool": "aunp-synthesis-research-script"},
                              headers=HEADERS, timeout=180)
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    else:
        return [{**h, "saved": False, "candidate": False} for h in batch]
    saved = set()
    for art in ARTICLE.findall(r.text):
        m = PMC_ID.search(art)
        if not m or "<body" not in art:
            continue
        pmcid = "PMC" + m.group(1)
        with open(os.path.join(OUTDIR, pmcid + ".xml"), "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n' + art)
        saved.add(pmcid)
    time.sleep(0.4)  # NCBI allows three requests a second without an API key
    rows = []
    for h in batch:
        path = os.path.join(OUTDIR, h["pmcid"] + ".xml")
        ok = os.path.exists(path)
        rows.append({**h, "saved": ok, "candidate": ok and is_candidate(path)})
    return rows


def merged(rows):
    """New rows plus earlier index rows for papers this run did not touch."""
    df = pd.DataFrame(rows)
    if os.path.exists(INDEX):
        old = pd.read_csv(INDEX)
        df = pd.concat([df, old[~old.pmcid.isin(df.pmcid)]], ignore_index=True)
    return df


def main():
    max_fetch = int(sys.argv[1]) if len(sys.argv) > 1 else MAX_FETCH
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(HITS):
        hits = json.load(open(HITS, encoding="utf-8"))
    else:
        hits = list({h["pmcid"]: h for h in search_all()}.values())  # cursor pages can repeat
        json.dump(hits, open(HITS, "w", encoding="utf-8"))
    done = already_extracted()
    hits = [h for h in hits if str(h.get("doi") or "").lower() not in done]
    print(len(hits), "search hits with a PMCID, not already extracted", flush=True)
    if len(hits) > max_fetch:
        hits = list(pd.Series(hits).sample(max_fetch, random_state=SEED))
        print("sampled", len(hits), f"(seed {SEED})", flush=True)
    have = [h for h in hits if os.path.exists(os.path.join(OUTDIR, h["pmcid"] + ".xml"))]
    need = [h for h in hits if h not in have]
    rows = [{**h, "saved": True, "candidate": is_candidate(os.path.join(OUTDIR, h["pmcid"] + ".xml"))}
            for h in have]
    batches = [need[i:i + 100] for i in range(0, len(need), 100)]
    print(len(have), "already on disk;", len(need), "to download in", len(batches), "batches",
          flush=True)
    for i, b in enumerate(batches, 1):
        rows += efetch_batch(b)
        df = merged(rows)
        df.to_csv(INDEX, index=False)
        print(f"batch {i}/{len(batches)}: {int(df.saved.sum())} saved; "
              f"{int(df.candidate.sum())} look like recipes", flush=True)
    merged(rows).to_csv(INDEX, index=False)


if __name__ == "__main__":
    main()
