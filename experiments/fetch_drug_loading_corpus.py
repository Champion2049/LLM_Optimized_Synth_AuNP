"""Fetch open-access full texts of gold-nanoparticle drug-loading papers from Europe PMC.

The synthesis corpus contains almost no drug-loading measurements (synthesis papers rarely load
drugs), so drug loading needs its own corpus. This searches Europe PMC for open-access papers
with full text that mention gold nanoparticles/nanorods in the title or abstract and drug loading,
loading efficiency/capacity or encapsulation efficiency anywhere, and saves their JATS XML to
experiments/fulltext_drug/<PMCID>.xml.

A paper is then marked as a candidate only if its text reports a loading percentage near a
loading term, so extraction effort goes to papers that can yield a value.

Usage: python experiments/fetch_drug_loading_corpus.py
Writes experiments/drug_loading_index.csv.
"""

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
OUTDIR = "experiments/fulltext_drug"
INDEX = "experiments/drug_loading_index.csv"
HEADERS = {"User-Agent": "aunp-synthesis-research-script/1.0"}
QUERY = ('(TITLE_ABS:"gold nanoparticle" OR TITLE_ABS:"gold nanoparticles" OR TITLE_ABS:"AuNPs" '
         'OR TITLE_ABS:"gold nanorods") AND ("drug loading" OR "loading efficiency" OR '
         '"loading capacity" OR "encapsulation efficiency") AND OPEN_ACCESS:y AND HAS_FT:y')
VALUE_NEAR_TERM = re.compile(
    r"(?:drug[- ]loading|loading (?:efficiency|capacity|content)|encapsulation efficiency|DLE|DLC|EE)"
    r"[^.%]{0,120}?\d+(?:\.\d+)?\s*%", re.I)


def get(url, timeout=12, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def search_all():
    hits, cursor = [], "*"
    while True:
        r = get(f"{API}/search", params={"query": QUERY, "format": "json", "pageSize": 1000,
                                          "cursorMark": cursor, "resultType": "lite"}, timeout=90)
        if r is None:
            break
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
    text = re.sub(r"<[^>]+>", " ", open(path, encoding="utf-8").read())
    return {**h, "saved": True, "candidate": bool(VALUE_NEAR_TERM.search(text))}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    hits = list({h["pmcid"]: h for h in search_all()}.values())  # cursor pages can repeat
    print(len(hits), "search hits with a PMCID", flush=True)
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for i, f in enumerate(as_completed([ex.submit(fetch, h) for h in hits]), 1):
            rows.append(f.result())
            if i % 50 == 0 or i == len(hits):
                df = pd.DataFrame(rows)
                df.to_csv(INDEX, index=False)
                print(f"{i}/{len(hits)} processed; {int(df.saved.sum())} saved; "
                      f"{int(df.candidate.sum())} report a loading percentage", flush=True)


if __name__ == "__main__":
    main()
