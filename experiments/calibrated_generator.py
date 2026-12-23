"""Generator v3: a synthesis simulator calibrated to real data, and whether it helps.

The v1/v2 generators were written by hand and their particle sizes were wrong by factors of
two to three for three routes. v3 replaces the hand-set numbers with ones fitted to the real
literature records, while keeping the structure chemistry gives us:

* Inputs are resampled from real recipes of the same route, so the simulated input space is
  the one chemists actually use (reagent ratios, gold concentration, temperature, time).
* log(size) is a per-route linear law in a few chemically motivated terms, with the sign of
  each coefficient fixed by prior knowledge (e.g. more citrate per gold -> smaller Turkevich
  particles; more NaBH4 -> smaller; more gold per growth step -> larger). Only magnitudes are
  fitted, by bounded least squares.
* Noise is log-normal with a per-route spread taken from the fit residuals.

To keep the test honest the generator is refit inside every training fold, and nothing from
a test fold is ever used to build it. We then compare, on the same folds:

  route median                   the floor any model must beat
  calibrated law                 the generator's own size law, used directly as a predictor
  synthetic only                 XGBoost trained on 20,000 simulated records
  real only                      XGBoost trained on the real training fold
  synthetic + real fine-tune     XGBoost pretrained on simulation, then boosted on real data

Usage: python experiments/calibrated_generator.py   (writes exp_generator_v3_results.json)
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import lsq_linear
from sklearn.model_selection import RepeatedKFold

sys.path.insert(0, os.path.dirname(__file__))
from real_data_model import SEED, features, load, metrics  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "exp_generator_v3_results.json"
N_SYNTH = 20_000

# per-route law: (feature column, required sign). +1 = size increases with it, -1 = decreases.
LAW = {
    "Turkevich": [("log1p_citrate_to_au", -1), ("temperature_c", -1), ("log_au_conc_mm", +1)],
    "Citrate-NaBH4": [("log1p_nabh4_to_au", -1), ("log1p_citrate_to_au", -1), ("log_au_conc_mm", +1)],
    "Seed-Mediated (citrate)": [("log_au_conc_mm", +1), ("log1p_citrate_to_au", -1), ("log_time_min", +1)],
    "Seed-Mediated (CTAB)": [("log_au_conc_mm", +1), ("log1p_ascorbic_to_au", -1), ("log_time_min", +1)],
    "Brust-Schiffrin": [("log1p_nabh4_to_au", -1), ("temperature_c", +1)],
    "Polyol": [("temperature_c", -1)],
}
XGB_PARAMS = dict(max_depth=3, eta=0.03, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, reg_lambda=5.0, objective="reg:squarederror", seed=SEED, nthread=8)


class CalibratedGenerator:
    def fit(self, d, X):
        self.routes = sorted(d.route.unique())
        self.medians = X.median()
        self.route_medians = {r: X[d.route.values == r].median() for r in self.routes}
        self.coef, self.sigma, self.pool = {}, {}, {}
        y = np.log(d.size_nm.values)
        for r in self.routes:
            m = d.route.values == r
            Xi = self._impute(X[m], r)
            cols = [c for c, _ in LAW.get(r, [])]
            signs = np.array([s for _, s in LAW.get(r, [])], dtype=float)
            A = np.column_stack([np.ones(m.sum())] + [Xi[c].values - self.route_medians[r][c] for c in cols]) \
                if cols else np.ones((m.sum(), 1))
            lb = [-np.inf] + [0 if s > 0 else -np.inf for s in signs]
            ub = [np.inf] + [np.inf if s > 0 else 0 for s in signs]
            if m.sum() >= 2 * (len(cols) + 1):
                sol = lsq_linear(A, y[m], bounds=(lb, ub)).x
            else:  # too few papers to fit slopes: route mean only
                sol = np.r_[y[m].mean(), np.zeros(len(cols))]
            self.coef[r] = (cols, sol)
            self.sigma[r] = float(np.std(y[m] - A @ sol)) if m.sum() > 2 else 0.5
            self.pool[r] = X[m].reset_index(drop=True)
        self.route_freq = d.route.value_counts(normalize=True)
        return self

    def _impute(self, Xr, r):
        return Xr.fillna(self.route_medians[r]).fillna(self.medians)

    def law(self, d, X):
        out = np.zeros(len(d))
        for r in self.routes:
            m = d.route.values == r
            if not m.any():
                continue
            cols, sol = self.coef[r]
            Xi = self._impute(X[m], r)
            A = np.column_stack([np.ones(m.sum())] + [Xi[c].values - self.route_medians[r][c] for c in cols])
            out[m] = A @ sol
        return out  # log size

    def sample(self, n, rng):
        routes = rng.choice(self.route_freq.index, size=n, p=self.route_freq.values)
        parts = []
        for r in self.routes:
            k = int((routes == r).sum())
            if k == 0:
                continue
            Xs = self.pool[r].sample(n=k, replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
            # jitter continuous inputs so the simulator is not a copy of the training papers
            for c in Xs.columns:
                if not c.startswith("route=") and c not in ("temperature_inferred", "seed_flag"):
                    sd = 0.1 * np.nanstd(self.pool[r][c]) if self.pool[r][c].notna().sum() > 1 else 0
                    Xs[c] = Xs[c] + rng.normal(0, sd, k) * Xs[c].notna()
            ds = pd.DataFrame({"route": [r] * k})
            ly = self.law(ds, Xs) + rng.normal(0, self.sigma[r], k)
            parts.append((Xs, ly))
        Xs = pd.concat([p[0] for p in parts], ignore_index=True)
        ys = np.concatenate([p[1] for p in parts])
        return Xs, ys


def run_split(d, X, tr, te, rng):
    dtr, dte = d.iloc[tr], d.iloc[te]
    Xtr, Xte = X.iloc[tr], X.iloc[te]
    ytr = np.log(dtr.size_nm.values)
    gen = CalibratedGenerator().fit(dtr, Xtr)
    Xs, ys = gen.sample(N_SYNTH, rng)

    preds = {}
    med = dtr.assign(ly=ytr).groupby("route").ly.median()
    preds["route median"] = te_route = np.exp(dte.route.map(med).fillna(np.median(ytr)).values)
    preds["calibrated law"] = np.exp(gen.law(dte, Xte))

    dsyn = xgb.DMatrix(Xs, label=ys)
    dtrain = xgb.DMatrix(Xtr, label=ytr)
    dtest = xgb.DMatrix(Xte)
    b_syn = xgb.train(XGB_PARAMS, dsyn, num_boost_round=400)
    preds["synthetic only"] = np.exp(b_syn.predict(dtest))
    b_real = xgb.train(XGB_PARAMS, dtrain, num_boost_round=400)
    preds["real only"] = np.exp(b_real.predict(dtest))
    b_ft = xgb.train(XGB_PARAMS, dtrain, num_boost_round=150, xgb_model=b_syn)
    preds["synthetic + real fine-tune"] = np.exp(b_ft.predict(dtest))
    return preds, gen


def main():
    d = load()
    routes = sorted(d.route.unique())
    X = features(d, routes)
    rng = np.random.default_rng(SEED)
    names = ["route median", "calibrated law", "synthetic only", "real only", "synthetic + real fine-tune"]

    rkf = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(X))
    reps = {n: [] for n in names}
    for rep in range(5):
        P = {n: np.zeros(len(d)) for n in names}
        for tr, te in rkf[rep * 5:(rep + 1) * 5]:
            p, _ = run_split(d, X, tr, te, rng)
            for n in names:
                P[n][te] = p[n]
        for n in names:
            reps[n].append(metrics(d.size_nm.values, P[n], d.route.values))
    cv = {}
    for n, ms in reps.items():
        cv[n] = {k: (round(float(np.mean([m[k] for m in ms])), 3) if k != "n" else ms[0]["n"]) for k in ms[0]}
        cv[n]["r2_log_sd"] = round(float(np.std([m["r2_log"] for m in ms])), 3)

    cutoff = int(np.nanmedian(d.year))  # same rule as real_data_model.time_split
    tr = np.where(d.year <= cutoff)[0]
    te = np.where(d.year > cutoff)[0]
    p, _ = run_split(d, X, tr, te, rng)
    ts = {n: metrics(d.size_nm.values[te], p[n], d.route.values[te]) for n in names}

    # the fitted generator on all data: its route medians and law coefficients, for the paper
    gen = CalibratedGenerator().fit(d, X)
    law = {r: {"intercept_size_nm": round(float(np.exp(sol[0])), 1),
               **{c: round(float(v), 3) for c, v in zip(cols, sol[1:])},
               "noise_log_sd": round(gen.sigma[r], 3), "n": int((d.route == r).sum())}
           for r, (cols, sol) in gen.coef.items()}
    Xs, ys = gen.sample(N_SYNTH, rng)
    syn_routes = np.array(routes)[np.argmax(Xs[[f"route={r}" for r in routes]].values, axis=1)]
    syn_med = pd.Series(np.exp(ys)).groupby(syn_routes).median().round(1).to_dict()
    real_med = d.groupby("route").size_nm.median().round(1).to_dict()

    res = {"cross_validation_5x5": cv, "time_split_median_year": {"cutoff_year": cutoff, "train_n": len(tr), "test_n": len(te), **ts}, "law_full_data": law,
           "median_size_synthetic_vs_real": {r: [syn_med.get(r), real_med[r]] for r in routes}}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
