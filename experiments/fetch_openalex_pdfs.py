"""Download legal open-access PDFs for the real-dataset papers, located through OpenAlex.

OpenAlex (api.openalex.org) records, for each DOI, whether an open-access copy exists and where:
publisher sites (gold, hybrid, bronze OA) or repositories (green OA). For every paper with a
direct PDF link this script downloads it to experiments/fulltext_pdf/<safe-doi>.pdf.

Rules:
* Only links OpenAlex lists as open access are fetched; only public DOIs are sent.
* A host that refuses automated access (403, 429, a CAPTCHA or HTML page instead of a PDF) is
  skipped, not worked around. After repeated refusals the host is skipped for the rest of the run.
* A file is kept only if it starts with the PDF signature and is under 40 MB. PDFs are only ever
  parsed for text, never opened or executed.
* Resumable; progress is saved to experiments/openalex_pdf_index.csv.

Usage: python experiments/fetch_openalex_pdfs.py
"""

import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import pandas as pd
import requests

DATA = "experiments/real_aunp_dataset.csv"
INDEX = "experiments/openalex_pdf_index.csv"
OUTDIR = "experiments/fulltext_pdf"
HEADERS = {"User-Agent": "aunp-synthesis-research-script/1.0 (open-access text mining for academic research)"}
MAX_BYTES = 40 * 1024 * 1024
WORKERS = 4
REFUSALS_BEFORE_SKIP = 5

refusals = Counter()
lock = threading.Lock()


def safe(doi):
    return doi.replace("/", "_").replace(":", "_")


def openalex_locations(dois):
    """Return {doi: [pdf_url, ...]} for a batch of up to 50 DOIs."""
    flt = "|".join("https://doi.org/" + d for d in dois)
    for attempt in range(4):
        try:
            r = requests.get("https://api.openalex.org/works",
                             params={"filter": "doi:" + flt, "per-page": 50,
                                     "select": "doi,open_access,best_oa_location,locations"},
                             headers=HEADERS, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    else:
        return {}
    out = {}
    for w in r.json().get("results", []):
        doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
        urls = []
        best = w.get("best_oa_location") or {}
        if best.get("pdf_url"):
            urls.append(best["pdf_url"])
        for loc in w.get("locations") or []:
            if loc.get("is_oa") and loc.get("pdf_url") and loc["pdf_url"] not in urls:
                urls.append(loc["pdf_url"])
        out[doi] = {"oa_status": (w.get("open_access") or {}).get("oa_status"), "urls": urls}
    return out


def download(doi, urls):
    path = os.path.join(OUTDIR, safe(doi) + ".pdf")
    if os.path.exists(path):
        return "already saved", None
    for url in urls:
        host = urlparse(url).netloc
        with lock:
            if refusals[host] >= REFUSALS_BEFORE_SKIP:
                continue
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, stream=True, allow_redirects=True)
            if r.status_code in (401, 403, 429):
                with lock:
                    refusals[host] += 1
                continue
            if r.status_code != 200:
                continue
            first = next(r.iter_content(8), b"")
            if not first.startswith(b"%PDF"):
                with lock:
                    refusals[host] += 1  # HTML landing page or challenge instead of a PDF
                continue
            size, chunks = len(first), [first]
            for chunk in r.iter_content(65536):
                size += len(chunk)
                if size > MAX_BYTES:
                    break
                chunks.append(chunk)
            if size > MAX_BYTES:
                continue
            data = b"".join(chunks)
            if b"%%EOF" not in data[-4096:]:
                continue  # connection closed early: incomplete file, do not keep it
            with open(path, "wb") as f:
                f.write(data)
            return "saved", host
        except requests.RequestException:
            continue
    return "no downloadable pdf", None


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dois = [d.lower() for d in pd.read_csv(DATA).doi.drop_duplicates()]
    done = pd.read_csv(INDEX) if os.path.exists(INDEX) else pd.DataFrame(columns=["doi"])
    seen = set(done.doi)
    rows = done.to_dict("records")
    todo = [d for d in dois if d not in seen]
    print(f"{len(seen)} done, {len(todo)} to process", flush=True)

    locs = {}
    for i in range(0, len(todo), 50):
        locs.update(openalex_locations(todo[i:i + 50]))
        time.sleep(0.2)
    with_pdf = [d for d in todo if locs.get(d, {}).get("urls")]
    print(f"OpenAlex: {len(locs)} found, {len(with_pdf)} with an open-access PDF link", flush=True)
    for d in todo:
        if d not in with_pdf:
            rows.append({"doi": d, "oa_status": locs.get(d, {}).get("oa_status"), "status": "no oa pdf link", "host": None})
    pd.DataFrame(rows).to_csv(INDEX, index=False)

    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(download, d, locs[d]["urls"]): d for d in with_pdf}
        for i, f in enumerate(as_completed(futs), 1):
            d = futs[f]
            status, host = f.result()
            rows.append({"doi": d, "oa_status": locs[d]["oa_status"], "status": status, "host": host})
            if i % 25 == 0 or i == len(with_pdf):
                df = pd.DataFrame(rows)
                df.to_csv(INDEX, index=False)
                print(f"{i}/{len(with_pdf)} attempted; {int(df.status.isin(['saved', 'already saved']).sum())} PDFs saved",
                      flush=True)
    print("hosts skipped after refusals:", {h: n for h, n in refusals.items() if n >= REFUSALS_BEFORE_SKIP})


if __name__ == "__main__":
    main()
