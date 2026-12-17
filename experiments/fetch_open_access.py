"""Fetch open-access full texts for the papers in the real dataset, from Europe PMC.

For every DOI in experiments/real_aunp_dataset.csv this looks the paper up in Europe PMC,
and when an open-access full text exists it saves the JATS XML to
experiments/fulltext/<safe-doi>.xml. Only public identifiers (DOIs) are sent.

Europe PMC occasionally leaves a request hanging, so each request has a short timeout and is
retried, a few workers run in parallel at a modest total rate, and progress is saved every
25 papers. The script resumes: papers already in the index are skipped.

Usage: python experiments/fetch_open_access.py
Writes experiments/open_access_index.csv (doi, pmcid, is_open_access, saved, status).
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

DATA = "experiments/real_aunp_dataset.csv"
INDEX = "experiments/open_access_index.csv"
OUTDIR = "experiments/fulltext"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
HEADERS = {"User-Agent": "aunp-synthesis-research-script/1.0"}
WORKERS, TIMEOUT, RETRIES = 4, 10, 4

_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update(HEADERS)
    return _local.s


def get(url, **kw):
    for attempt in range(RETRIES):
        try:
            r = session().get(url, timeout=TIMEOUT, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(str(r.status_code))
            return r
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def safe(doi):
    return doi.replace("/", "_").replace(":", "_")


def process(doi):
    r = get(f"{API}/search", params={"query": f'DOI:"{doi}"', "resultType": "lite", "format": "json"})
    if r is None:
        return {"doi": doi, "pmcid": None, "is_open_access": None, "saved": False, "status": "lookup failed"}
    hits = r.json().get("resultList", {}).get("result", [])
    if not hits:
        return {"doi": doi, "pmcid": None, "is_open_access": False, "saved": False, "status": "not in Europe PMC"}
    h = hits[0]
    pmcid = h.get("pmcid")
    oa = h.get("isOpenAccess") == "Y" and bool(pmcid)
    if not oa:
        return {"doi": doi, "pmcid": pmcid, "is_open_access": False, "saved": False, "status": "not open access"}
    path = os.path.join(OUTDIR, safe(doi) + ".xml")
    if os.path.exists(path):
        return {"doi": doi, "pmcid": pmcid, "is_open_access": True, "saved": True, "status": "already saved"}
    r = get(f"{API}/{pmcid}/fullTextXML")
    if r is None or r.status_code != 200 or not r.text.lstrip().startswith("<"):
        return {"doi": doi, "pmcid": pmcid, "is_open_access": True, "saved": False, "status": "full text unavailable"}
    with open(path, "w", encoding="utf-8") as f:
        f.write(r.text)
    return {"doi": doi, "pmcid": pmcid, "is_open_access": True, "saved": True, "status": "saved"}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dois = pd.read_csv(DATA).doi.drop_duplicates().tolist()
    rows = []
    if os.path.exists(INDEX):
        prev = pd.read_csv(INDEX)
        if "status" in prev:  # keep completed lookups; retry failures
            rows = prev[prev.status != "lookup failed"].to_dict("records")
    seen = {r["doi"] for r in rows}
    todo = [d for d in dois if d not in seen]
    print(f"{len(seen)} already done, {len(todo)} to look up", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(process, d) for d in todo]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 25 == 0 or i == len(todo):
                pd.DataFrame(rows).to_csv(INDEX, index=False)
                done = pd.DataFrame(rows)
                print(f"{len(done)}/{len(dois)} looked up; {int(done.saved.sum())} full texts saved; "
                      f"{int((done.status == 'lookup failed').sum())} failed", flush=True)


if __name__ == "__main__":
    main()
