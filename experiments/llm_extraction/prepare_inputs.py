"""Turn open-access JATS full texts into short, relevant inputs for LLM extraction.

For each XML in experiments/fulltext/, keep:
  * every section whose title looks like synthesis / preparation / experimental / methods,
  * every other sentence that reports a size, TEM, DLS, zeta potential, or drug loading.
Captions and references are dropped. Output: experiments/llm_extraction/inputs/<safe-doi>.txt,
capped at MAX_CHARS, with the DOI on the first line. Nothing is paraphrased: every kept
character is verbatim from the paper, so the verification step can check quotes against it.

Usage: python experiments/llm_extraction/prepare_inputs.py
"""

import glob
import os
import re
from xml.etree.ElementTree import ParseError

from defusedxml import DefusedXmlException

import defusedxml.ElementTree as ET  # downloaded XML: no external entities, no entity expansion

import pandas as pd

FULLTEXT = "experiments/fulltext"
OUT = "experiments/llm_extraction/inputs"
INDEX = "experiments/open_access_index.csv"
MAX_CHARS = 12_000

METHOD_TITLE = re.compile(r"synthe|prepar|experiment|method|material|fabricat|procedure", re.I)
SKIP_TITLE = re.compile(r"reference|acknowledg|author|funding|conflict|supporting|abbreviation", re.I)
SIGNAL = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:±\s*\d+(?:\.\d+)?\s*)?nm\b|\bTEM\b|hydrodynamic|DLS|zeta|ζ|"
    r"drug loading|loading (?:capacity|efficiency|content)|encapsulation efficiency|"
    r"citrate|HAuCl|chloroauric|borohydride|ascorbic|CTAB|seed", re.I)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def text_of(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def sections(root):
    body = root.find(".//body")
    if body is None:
        return []
    out = []
    for sec in body.iter("sec"):
        title_el = sec.find("title")
        title = text_of(title_el) if title_el is not None else ""
        paras = [text_of(p) for p in sec.findall("p")]
        out.append((title, paras))
    return out


def build(path):
    root = ET.parse(path).getroot()
    for tag in ("fig", "table-wrap", "ref-list", "fn-group", "ack"):
        for parent in root.iter():
            for child in list(parent):
                if child.tag == tag:
                    parent.remove(child)
    kept_method, kept_signal = [], []
    for title, paras in sections(root):
        if SKIP_TITLE.search(title):
            continue
        if METHOD_TITLE.search(title):
            kept_method.append(f"## {title}\n" + "\n".join(p for p in paras if p))
        else:
            for p in paras:
                for s in SENT.split(p):
                    if SIGNAL.search(s):
                        kept_signal.append(s)
    text = "\n\n".join(kept_method)
    if kept_signal:
        text += "\n\n## Other sentences reporting sizes, characterization or loading\n" + "\n".join(kept_signal)
    return text[:MAX_CHARS]


PDF_DIR = "experiments/fulltext_pdf"
PDF_METHODS_START = re.compile(r"\n\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:experimental(?: section| details| procedures?)?|"
                               r"materials and methods|methods|methods and materials|synthesis of)\s*\n", re.I)
PDF_METHODS_END = re.compile(r"\n\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:results(?: and discussion)?|"
                             r"conclusions?|acknowledge?ments?|references)\s*\n", re.I)
PDF_REFS = re.compile(r"\n\s*(?:references|bibliography|notes and references)\s*\n", re.I)


def pdf_text(path):
    """Text only. PyMuPDF first; pypdf as a fallback for files PyMuPDF refuses."""
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except Exception:  # noqa: BLE001 - any parser failure falls through to the second parser
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(path).pages)


def build_pdf(path):
    raw = pdf_text(path)
    raw = re.sub(r"-\n(?=[a-z])", "", raw)          # re-join words hyphenated across lines
    refs = PDF_REFS.search(raw)
    body = raw[:refs.start()] if refs else raw
    methods = ""
    m = PDF_METHODS_START.search(body)
    if m:
        end = PDF_METHODS_END.search(body, m.end())
        methods = body[m.start():end.start() if end else m.start() + 8000]
    rest = body.replace(methods, " ") if methods else body
    flat = re.sub(r"\s+", " ", rest)
    signal = [x for x in SENT.split(flat) if SIGNAL.search(x) and len(x) < 600]
    text = "## Methods (from PDF)\n" + re.sub(r"[ \t]*\n[ \t]*", " ", methods).strip() if methods else ""
    if signal:
        text += "\n\n## Other sentences reporting sizes, characterization or loading\n" + "\n".join(signal)
    return text[:MAX_CHARS]


def main():
    os.makedirs(OUT, exist_ok=True)
    dois = pd.read_csv("experiments/real_aunp_dataset.csv").doi.drop_duplicates()
    doi_of = {d.replace("/", "_").replace(":", "_").lower(): d for d in dois}
    n, empty, failed = 0, 0, 0
    jobs = [(f, "xml") for f in sorted(glob.glob(os.path.join(FULLTEXT, "*.xml")))] + \
           [(f, "pdf") for f in sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))]
    for f, kind in jobs:
        key = os.path.splitext(os.path.basename(f))[0].lower()
        out = os.path.join(OUT, key + ".txt")
        if kind == "pdf" and os.path.exists(out):
            continue  # an XML version (preferred) already produced this paper's input
        try:
            txt = build(f) if kind == "xml" else build_pdf(f)
        except (ParseError, DefusedXmlException, RuntimeError, ValueError) if kind == "xml" else Exception:  # noqa: BLE001
            failed += 1
            continue
        if len(txt) < 300:
            empty += 1
            continue
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(f"DOI: {doi_of.get(key, key)}\n\n{txt}\n")
        n += 1
    print(f"{n} inputs written; {empty} with no relevant text; {failed} unparseable")


if __name__ == "__main__":
    main()
