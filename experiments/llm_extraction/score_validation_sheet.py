"""Accuracy of the extracted values from the filled-in validation sheet, with Wilson 95% intervals.

"Cannot tell" is counted as not correct in the reported accuracy, and the share of such answers is given too.
Agreement between two checkers is reported on the rows both answered (raw agreement and Cohen's kappa).

Usage: python experiments/llm_extraction/score_validation_sheet.py [filled_sheet.xlsx]
Writes validation_results.json once every row has an answer; prints a partial score before that.
"""

import json
import os
import sys
from collections import Counter

from openpyxl import load_workbook
HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return mid - half, mid + half


def share(answers):
    n, ok = len(answers), answers.count("Correct")
    lo, hi = wilson(ok, n) if n else (0, 0)
    return {"n": n, "correct": ok, "wrong": answers.count("Wrong"), "cannot_tell": answers.count("Cannot tell"),
            "accuracy": round(ok / n, 3) if n else None, "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return {"n": n, "agreement": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "validation_sheet.xlsx")
    key = json.load(open(os.path.join(HERE, "validation_sheet_key.json"), encoding="utf-8"))
    rows = [r for r in load_workbook(path, read_only=True)["Values"].iter_rows(min_row=2, values_only=True) if r[0]]
    done = [(key[int(r[0]) - 1], r[8], r[10], r[12] if len(r) > 12 else None) for r in rows if r[8]]
    out = {"rows": len(rows), "answered": len(done), "checkers": sorted({str(d[2]).strip().upper() for d in done if d[2]})}
    for tier in ("main", "second"):
        got = [(k["kind"], a) for k, a, _, _ in done if k["tier"] == tier]
        out[tier] = {"all": share([a for _, a in got]),
                     **{kind: share([a for q, a in got if q == kind]) for kind in ("size", "temperature", "time", "reagent amount")}}
    both = [(a, b) for _, a, _, b in done if b]
    if both:
        out["two_checkers"] = kappa(both)
    print(json.dumps(out, indent=1))
    if len(done) == len(rows):
        json.dump(out, open(os.path.join(HERE, "validation_results.json"), "w"), indent=1)
        print("complete: wrote validation_results.json")
    else:
        print(f"{len(rows) - len(done)} rows still without an answer; validation_results.json not written")


if __name__ == "__main__":
    main()
