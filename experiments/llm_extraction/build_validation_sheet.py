"""Draw the sample of extracted values that people check against the papers, as an Excel sheet.

200 values, drawn at random within strata (tier x kind of value). Values from papers that were already read while
the second-tier check was being developed are left out, so the sheet measures accuracy on papers nobody tuned on.
Rows are shuffled and the tier is not shown to the checker; it is in validation_sheet_key.json.

The sheet quotes the papers, so it is not committed. score_validation_sheet.py turns the answers into accuracies.

Usage: python experiments/llm_extraction/build_validation_sheet.py
"""

import json
import os
import random
import sys

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import curated_models as M  # noqa: E402
import verify_extractions as V  # noqa: E402
from collections import Counter  # noqa: E402

SHEET = os.path.join(HERE, "validation_sheet.xlsx")
KEY = os.path.join(HERE, "validation_sheet_key.json")
STRATA = {("main", "size"): 60, ("main", "temperature"): 20, ("main", "time"): 20, ("main", "reagent amount"): 20,
          ("second", "size"): 40, ("second", "temperature"): 15, ("second", "time"): 15, ("second", "reagent amount"): 10}
FOLDERS = {"main": (("inputs", "outputs"), ("synth_inputs", "synth_outputs")), "second": (("synth_inputs", "qwen_outputs"),)}
QUESTION = {
    "size": "Is this the measured (TEM/SEM) diameter of the gold particles made by this synthesis?",
    "temperature": "Is this the temperature of the step in which the gold is reduced or grown?",
    "time": "Is this the duration of the step in which the gold is reduced or grown?",
    "reagent amount": "Is this the amount of this reagent used in this synthesis?",
}
ANSWERS = ["Correct", "Wrong", "Cannot tell"]
AMOUNTS = (("volume_mL", "mL", "vol"), ("concentration_mM", "mM", "conc"), ("mass_mg", "mg", "mass"))


def paper(tier, key):
    for src, out in FOLDERS[tier]:
        a, b = os.path.join(HERE, src, key + ".txt"), os.path.join(HERE, out, key + ".json")
        if os.path.exists(a) and os.path.exists(b):
            return V.norm(open(a, encoding="utf-8").read()), json.load(open(b, encoding="utf-8-sig"))
    return None, None


def candidates():
    dev = {i.split("|")[1] for ids in json.load(open(M_DEV)).values() for i in ids}
    d = M.load(("main", "second"))
    pool = {k: [] for k in STRATA}
    for r in d.itertuples():
        if r.tier == "second" and r.key in dev:
            continue
        src, ex = paper(r.tier, r.key)
        s = next((s for s in (ex or {}).get("syntheses") or [] if s.get("id") == r.id), None)
        if s is None:
            continue
        base = {"tier": r.tier, "key": r.key, "synthesis": r.id, "doi": r.doi,
                "about": f"{r.route}; reagents: " + ", ".join(dict.fromkeys(x.get("name") or "?" for x in s.get("reagents") or []))[:220]}

        def add(kind, shown, obj):
            ev = V.norm(obj.get("evidence"))
            at = src.find(ev)
            if ev and at >= 0:
                pool[(r.tier, kind)].append({**base, "kind": kind, "value": shown, "quote": ev,
                    "context": ("..." + src[max(0, at - 350):at] + ">>> " + ev + " <<<" + src[at + len(ev):at + len(ev) + 250] + "...")})
        add("size", f"{r.size_nm:g} nm", s["product"]["tem_diameter_nm"])
        if r.temperature_c == r.temperature_c and isinstance(s.get("temperature_C"), dict) and s["temperature_C"].get("value") is not None:
            add("temperature", f"{r.temperature_c:g} °C", s["temperature_C"])
        if r.time_min == r.time_min and isinstance(s.get("time_min"), dict):
            add("time", f"{r.time_min:g} min", s["time_min"])
        amounts = [(x, f, u) for x in s.get("reagents") or [] for f, u, dim in AMOUNTS
                   if x.get("role") in ("gold", "reducer", "reducing agent", "stabilizer") and x.get(f) is not None
                   and V.check_amount(x[f], x.get("evidence"), src, dim) is not None]
        if amounts:
            x, f, u = random.choice(amounts)
            add("reagent amount", f"{x['name']}: {x[f]:g} {u}", x)
    return pool


M_DEV = os.path.join(HERE, "second_tier_check_development_ids.json")


def main():
    random.seed(20261223)
    V.stats = Counter()
    pool, rows = candidates(), []
    for k, n in STRATA.items():
        seen, take = set(), []
        for c in random.sample(pool[k], len(pool[k])):  # one value per paper within a stratum
            if c["key"] not in seen:
                seen.add(c["key"])
                take.append(c)
            if len(take) == n:
                break
        rows += take
    random.shuffle(rows)

    wb = Workbook()
    info = wb.active
    info.title = "Read me first"
    for line in ["Checking extracted values against the papers",
                 "",
                 "Each row of the sheet 'Values' is one number a language model read from a paper. Please check it in the paper.",
                 "1. Read the question, the value and the quoted text. The passage around the quote is given; the quote is between >>> and <<<.",
                 "2. If the passage does not settle it, open the paper with the link. Many wrong values can only be seen in the paper.",
                 "3. Choose Correct, Wrong or Cannot tell in the green column. If it is wrong, type the right value (or 'not stated').",
                 "4. Type your initials in 'Checked by'.",
                 "",
                 "Count a value as Wrong if the number is real but belongs to something else: another sample, a coated particle, a DLS size,",
                 "a nanorod length, a washing or extract-preparation step, or a value quoted from another paper.",
                 "Please do not use an AI tool to answer: the point is a check by a person.",
                 "The first 40 rows should be done by two people without looking at each other's answers (use the 'Second checker' columns).",
                 "",
                 "Rows checked so far:"]:
        info.append([line])
    info["A1"].font = Font(bold=True, size=14)
    info.column_dimensions["A"].width = 130
    info["B14"] = '=COUNTA(Values!I2:I201)&" of 200"'
    info.column_dimensions["B"].width = 14

    ws = wb.create_sheet("Values")
    head = ["No.", "Question", "Value recorded", "Synthesis it is recorded for", "Quoted text", "Passage around the quote", "Paper", "Section id",
            "Your answer", "Right value if wrong", "Checked by", "Notes", "Second checker: answer", "Second checker: initials"]
    ws.append(head)
    for i, r in enumerate(rows, 1):
        link = f"https://pmc.ncbi.nlm.nih.gov/articles/{r['key']}/" if r["key"].startswith("PMC") else f"https://doi.org/{r['doi']}"
        clean = lambda t: "".join(ch for ch in t if ch >= " ").lstrip("=+")
        ws.append([i, QUESTION[r["kind"]], clean(r["value"]), clean(r["about"]), clean(r["quote"]), clean(r["context"]), "open paper", r["synthesis"]])
        c = ws.cell(i + 1, 7)
        c.hyperlink, c.font = link, Font(color="0563C1", underline="single")
    fill = PatternFill("solid", fgColor="E2F0D9")
    for col, width in zip("ABCDEFGHIJKLMN", (6, 34, 24, 38, 45, 80, 12, 10, 15, 20, 12, 30, 18, 16)):
        ws.column_dimensions[col].width = width
        ws[f"{col}1"].font = Font(bold=True)
        for cell in ws[col]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i in range(2, len(rows) + 2):
        ws[f"I{i}"].fill = fill
        if i <= 41:
            ws[f"M{i}"].fill = fill
    dv = DataValidation(type="list", formula1='"' + ",".join(ANSWERS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"I2:I{len(rows) + 1}")
    dv.add("M2:M41")
    ws.conditional_formatting.add(f"I2:I{len(rows) + 1}", FormulaRule(formula=['$I2="Wrong"'], fill=PatternFill("solid", bgColor="F8CBAD")))
    ws.freeze_panes = "D2"
    ws.column_dimensions["H"].hidden = True
    wb.save(SHEET)
    json.dump([{k: r[k] for k in ("tier", "kind", "key", "synthesis", "value")} for r in rows], open(KEY, "w", encoding="utf-8"), indent=0, ensure_ascii=False)
    print(len(rows), Counter((r["tier"], r["kind"]) for r in rows), {k: len(v) for k, v in pool.items()})


if __name__ == "__main__":
    main()
