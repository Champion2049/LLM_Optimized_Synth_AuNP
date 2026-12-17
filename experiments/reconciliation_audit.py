"""
Experiment 5: exhaustive audit of the recommender's reconciliation guarantee.

Two checks.

(a) Enumeration. ``_reconcile_banner`` is a total function of
    (success_prediction, has_deviations). Every point of that domain is enumerated and the
    returned banner inspected, so the "never silently contradicts the classifier" property
    is established by case coverage rather than by sampling.

(b) Whole-dataset run. ``build_recommendation_report`` is executed over all 20,000 records,
    feeding each record's own property values as the predicted properties and its own
    Successful_Treatment label as the classifier verdict. This exercises the reconciliation
    across the real joint distribution of (verdict, in-range status) instead of a 400-row
    sample. The failure the audit looks for is a report that says nothing needs adjusting
    while the verdict is "unsuccessful".

Results for: Section 5.9.
Run from anywhere: python experiments/reconciliation_audit.py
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
import sys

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

print("(a) enumeration of the reconciliation domain")
ok = True
for verdict in (True, False):
    for has_dev in (True, False):
        b = rec._reconcile_banner(verdict, has_dev)
        state = "OK " if b else "MISSING"
        if not b:
            ok = False
        print(f"    verdict={str(verdict):5s} deviations={str(has_dev):5s} -> {state}: "
              f"{(b or '')[:78]}")
print(f"    verdict=None  -> {rec._reconcile_banner(None, True)!r} (no claim to reconcile)")
print(f"    all four cases produce an explicit banner: {ok}\n")

print("(b) whole-dataset run")
df = pd.read_csv("aunp_synthesis_realistic_v2.csv")
counts = {"succ_inrange": 0, "succ_outrange": 0, "unsucc_inrange": 0, "unsucc_outrange": 0}
violations = 0
no_banner = 0

for row in df.itertuples(index=False):
    preds = {p: getattr(row, p) for p in PROPS}
    verdict = bool(row.Successful_Treatment)
    user_input = {"Reducer": row.Reducer, "Stabilizer": row.Stabilizer,
                  "Morphology": row.Morphology}
    rep = rec.build_recommendation_report(
        user_input, preds, CRITERIA, "Cancer Treatment (General)",
        success_prediction=verdict)
    has_dev = bool(rep["deviations"])
    key = ("succ" if verdict else "unsucc") + ("_outrange" if has_dev else "_inrange")
    counts[key] += 1

    md = rep["markdown"]
    banner = rec._reconcile_banner(verdict, has_dev)
    if banner is None or banner not in md:
        no_banner += 1
    # the failure mode: an "unsuccessful" verdict presented with nothing to adjust and
    # no explanation of the disagreement
    if not verdict and not has_dev and "necessary but not sufficient" not in md:
        violations += 1

n = len(df)
print(f"    records audited                       : {n}")
print(f"    successful   + all properties in range: {counts['succ_inrange']}")
print(f"    successful   + one or more out of range: {counts['succ_outrange']}")
print(f"    unsuccessful + all properties in range: {counts['unsucc_inrange']}")
print(f"    unsuccessful + one or more out of range: {counts['unsucc_outrange']}")
print(f"    reports missing a reconciliation banner: {no_banner}")
print(f"    silent contradictions                  : {violations}")

sys.exit(0 if (ok and violations == 0 and no_banner == 0) else 1)
