"""
Derive data-grounded suitability ranges for the 'Cancer Treatment (General)' use-case.

Motivation
----------
The original ideal ranges were hand-picked literature values that did not match the
``Successful_Treatment`` label in this dataset: only ~82% of "all-in-range" syntheses are
actually successful, and the ranges miss ~half of the genuinely successful ones. That
mismatch is why the rule-based recommender could say "no adjustments required" next to a
model verdict of "Unsuccessful".

This script recovers the ranges that the success label actually implies, by taking the
5th-95th percentile of each property over the SUCCESSFUL subset.

Protocol
--------
The percentiles are fitted on the TRAINING split only, and the precision/recall
diagnostics are reported on an independent held-out split that the fit never saw. Fitting
and scoring on the same records cannot separate a real improvement from a fit to its own
evaluation set, so both numbers are printed and the gap between them is the optimism
introduced by reuse. The split matches the one used by the training scripts: 80/20,
stratified on ``Successful_Treatment``, ``random_state=42``.

Run:
    python derive_criteria.py
It prints a ready-to-paste criteria dict plus held-out diagnostics.
Only the use-case backed by the ``Successful_Treatment`` label can be validated this way;
the other UI use-cases remain literature-based targets (documented as such).
"""

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_FILE = "aunp_synthesis_realistic_v2.csv"
TARGETS = [
    "Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
    "Targeting_Efficiency", "Cytotoxicity",
]
LOW_PCTILE, HIGH_PCTILE = 5, 95  # central 90% of the successful population
TEST_SIZE = 0.2
RANDOM_STATE = 42

# The windows these replace, kept so the two can be scored on identical held-out data.
LITERATURE_RANGES = {
    "Particle_Size_nm": (10, 150),
    "Particle_Width_nm": (5, 40),
    "Drug_Loading_Efficiency": (30, 60),
    "Targeting_Efficiency": (40, 60),
    "Cytotoxicity": (10, 30),
}


def derive_ranges(df: pd.DataFrame, low=LOW_PCTILE, high=HIGH_PCTILE) -> dict:
    """Return {property: (low, high)} from the percentiles of the successful subset."""
    succ = df[df["Successful_Treatment"] == 1]
    ranges = {}
    for t in TARGETS:
        lo, hi = np.percentile(succ[t], [low, high])
        ranges[t] = (round(float(lo), 1), round(float(hi), 1))
    return ranges


def diagnostics(df: pd.DataFrame, ranges: dict) -> dict:
    """Precision = P(success | all-in-range); recall = fraction of successes captured."""
    mask = np.ones(len(df), dtype=bool)
    for t, (lo, hi) in ranges.items():
        mask &= df[t].between(lo, hi)
    in_range = df[mask]
    n_succ = int(df["Successful_Treatment"].sum())
    return {
        "in_range_rows": int(mask.sum()),
        "precision": float(in_range["Successful_Treatment"].mean()) if mask.sum() else 0.0,
        "recall": float(in_range["Successful_Treatment"].sum() / n_succ) if n_succ else 0.0,
        "base_rate": float(df["Successful_Treatment"].mean()),
        "n_successful": n_succ,
        "n_rows": int(len(df)),
    }


def _pct1(x: float) -> float:
    """Round half-up to one decimal, so printed percentages match the manuscript."""
    return math.floor(x * 10 + 0.5) / 10


def report(name: str, diag: dict) -> None:
    print(f"    {name:28s} "
          f"in-range {diag['in_range_rows']:5d} ({_pct1(100*diag['in_range_rows']/diag['n_rows']):4.1f}%)  "
          f"precision {100*diag['precision']:5.1f}%  "
          f"recall {100*diag['recall']:5.1f}%  "
          f"lift {diag['precision']/diag['base_rate']:.2f}x")


if __name__ == "__main__":
    df = pd.read_csv(DATA_FILE)
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=df["Successful_Treatment"],
    )

    ranges = derive_ranges(train)

    print(f"Fitted on the {LOW_PCTILE}th-{HIGH_PCTILE}th percentile of "
          f"{int(train['Successful_Treatment'].sum())} successful syntheses "
          f"in the training split of {DATA_FILE} "
          f"({len(train)} train / {len(test)} held out)\n")

    print("ideal_range per property:")
    for t, (lo, hi) in ranges.items():
        print(f"    {t:28s} ({lo}, {hi})")

    print(f"\nHeld-out diagnostics (base success rate "
          f"{100*test['Successful_Treatment'].mean():.1f}%):")
    report("literature windows", diagnostics(test, LITERATURE_RANGES))
    report("data-derived windows", diagnostics(test, ranges))

    print("\nSame windows scored on the training split they were fitted to")
    print("(the gap against the held-out row above is the optimism from reuse):")
    report("data-derived windows", diagnostics(train, ranges))
