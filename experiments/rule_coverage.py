"""
Experiment 6: rule-table coverage over the whole dataset.

For every record, compute the ranked deviations against the fitted suitability windows and
count how many of them find a rule in the (method, property, direction) table versus how
many hit the "flagged for chemist review" fallback. Reports coverage per property and per
method, so the gaps are named rather than summarized as "most".

Results for: Section 5.10.
Run from anywhere: python experiments/rule_coverage.py
"""
import os as _os
import sys as _sys

# Run from the repository root regardless of where this script is invoked from, so the
# relative paths to the dataset and to recommender.py resolve.
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_os.chdir(_ROOT)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import importlib.util
from collections import Counter

import pandas as pd

spec = importlib.util.spec_from_file_location("rec", "recommender.py")
rec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rec)

def _fitted_criteria():
    """The suitability windows the paper reports: 5th-95th percentile of the successful
    subset of the training split (derive_criteria.py), not hard-coded values."""
    import pandas as _pd
    from sklearn.model_selection import train_test_split as _tts
    from derive_criteria import derive_ranges
    _df = _pd.read_csv("aunp_synthesis_realistic_v2.csv")
    _tr, _ = _tts(_df, test_size=0.2, random_state=42, stratify=_df["Successful_Treatment"])
    return {k: {"ideal_range": v, "description": ""} for k, v in derive_ranges(_tr).items()}


CRITERIA = _fitted_criteria()
PROPS = list(CRITERIA)

df = pd.read_csv("aunp_synthesis_realistic_v2.csv")

applied = Counter()
unmatched = Counter()
records_with_dev = 0
records_fully_covered = 0
total_dev = 0

for row in df.itertuples(index=False):
    preds = {p: getattr(row, p) for p in PROPS}
    user_input = {"Reducer": row.Reducer, "Stabilizer": row.Stabilizer,
                  "Morphology": row.Morphology}
    r = rec.build_recommendation_report(
        user_input, preds, CRITERIA, "Cancer Treatment (General)",
        max_items=len(PROPS), success_prediction=bool(row.Successful_Treatment))
    devs = r["deviations"]
    if not devs:
        continue
    records_with_dev += 1
    total_dev += len(devs)
    for a in r["applied"]:
        d = a["dev"]
        applied[(d["property"], d["direction"])] += 1
    for d in r["unmatched"]:
        unmatched[(d["property"], d["direction"])] += 1
    if not r["unmatched"]:
        records_fully_covered += 1

n_app, n_unm = sum(applied.values()), sum(unmatched.values())
print(f"records with at least one deviation : {records_with_dev} of {len(df)}")
print(f"deviations raised (top-{len(PROPS)} shown) : {n_app + n_unm}")
print(f"    matched to a rule               : {n_app} ({100*n_app/(n_app+n_unm):.1f}%)")
print(f"    flagged for chemist review      : {n_unm} ({100*n_unm/(n_app+n_unm):.1f}%)")
print(f"records where every deviation matched: {records_fully_covered} "
      f"({100*records_fully_covered/records_with_dev:.1f}% of records with deviations)")

print("\nmatched, by (property, direction):")
for k, v in applied.most_common():
    print(f"    {k[0]:26s} {k[1]:10s} {v:6d}")
if unmatched:
    print("\nUNMATCHED, by (property, direction):")
    for k, v in unmatched.most_common():
        print(f"    {k[0]:26s} {k[1]:10s} {v:6d}")
else:
    print("\nno unmatched deviations on this dataset")
