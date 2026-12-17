"""
External validation on real synthesis records from the text-mined AuNP corpus.

Everything else in the paper is measured on simulated data. This script asks the question
that cannot be answered there: given the parameters a real paper reports, does a model
trained on the generator predict the particle size the paper measured?

Extraction (paper level, deliberately conservative)
----------------------------------------------------
* Gold only: some listed material must be a gold(III) precursor.
* Route from the listed reagents, assigned only when unambiguous:
    Seed-Mediated   corpus seed-mediated flag, or ascorbic acid with CTAB
    Brust-Schiffrin NaBH4 with tetraoctylammonium bromide
    Polyol          ethylene glycol with PVP
    Turkevich       citrate, and none of the reagents above
  Anything else is dropped.
* Size: values from characterization paragraphs whose only unit is nm, kept if 1-300 nm;
  a range "a - b" counts as its midpoint. The paper's size is the median of those values.
  Papers often report several samples; the median is a paper-level summary, not a matched
  (conditions, size) pair, and that is the main limitation of this test.
* Temperature: the highest reaction temperature the paper reports; time: the time attached
  to that step, otherwise the median reported time. pH is almost never extracted, so the
  model receives the midpoint of the route's own training range.

Evaluation
----------
* In-domain records: temperature and time both reported and inside the route's training
  range (time within 0.4x-2.5x of nominal). This is the primary test.
* Models: Keras hybrid and XGBoost on the five controllable inputs, trained on the same
  80% training split of v2 as everywhere else; baselines are the synthetic route mean
  (lookup) and the synthetic global mean.
* Metrics: MAE, median absolute error, R^2, Spearman rho overall and within route.
* Direction check: within each route, Spearman correlation between temperature (and time)
  and measured size in the real records, against the sign the v2 generator assumes. This
  tests the generator's assumptions directly, independent of any model.

Run from anywhere: python experiments/real_data_validation.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_os.chdir(_ROOT)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf  # noqa: E402  must precede numpy/sklearn on Windows builds

import json  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils import class_weight  # noqa: E402

CORPUS_ZIP = "aunp-synthesis_dataset_2021-9-14.json.zip"
CORPUS_MEMBER = "aunp-synthesis_dataset_2021-9-14.json"
DATA_FILE = "aunp_synthesis_realistic_v2.csv"
EXTRACTED_CSV = "experiments/real_records_extracted.csv"
SEED, TEST_SIZE = 42, 0.2

REG = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
       "Targeting_Efficiency", "Cytotoxicity"]
CLS = "Successful_Treatment"
COLS = ["Reducer", "Stabilizer", "Temperature_C", "Time_min", "pH"]

# route -> (reducer, stabilizer, temperature range, pH range, nominal time in minutes)
# nominal time = route base time x mean reducer time factor in the generator
ROUTES = {
    "Turkevich":       ("citrate", "citrate", (90, 100), (5, 7), 15 * 1.0),
    "Seed-Mediated":   ("ascorbic_acid", "CTAB", (25, 40), (2, 4), 120 * 0.75),
    "Brust-Schiffrin": ("NaBH4", "TOAB", (0, 25), (8, 11), 60 * 0.45),
    "Polyol":          ("ethylene_glycol", "PVP", (140, 200), (7, 9), 45 * 0.65),
}
# sign of d(size)/d(temperature) and d(size)/d(time) assumed by generate_dataset_v2.py
ASSUMED_SIGN = {"Turkevich": (-1, +1), "Seed-Mediated": (-1, +1),
                "Brust-Schiffrin": (+1, +1), "Polyol": (-1, +1)}

PAT = {
    "gold": r"haucl|chloroaur|tetrachloroaur|gold\s*\(iii\)|gold chloride|hydrogen tetrachloro",
    "citrate": r"citrate",
    "nabh4": r"borohydride|nabh",
    "aa": r"ascorbic",
    "eg": r"ethylene glycol",
    "ctab": r"ctab|cetyltrimethylammonium|hexadecyltrimethylammonium|cetyl trimethyl",
    "pvp": r"\bpvp\b|polyvinylpyrrolidone|poly\s*\(\s*vinyl\s*pyrrolidone|polyvinyl pyrrolidone",
    "toab": r"toab|tetraoctylammonium|tetra-n-octylammonium",
}
NUM = re.compile(r"\d+(?:\.\d+)?")


def _celsius(v, unit):
    return v - 273.15 if (unit or "").strip().lower() == "k" else v


def _minutes(v, unit):
    u = (unit or "").lower()
    if u.startswith("min"):
        return v
    if u.startswith("h"):
        return v * 60
    if u.startswith("s"):
        return v / 60
    if u.startswith("d"):
        return v * 1440
    return None


def extract():
    with zipfile.ZipFile(CORPUS_ZIP) as z:
        corpus = json.load(z.open(CORPUS_MEMBER))
    rows, counts = [], {}

    def bump(k):
        counts[k] = counts.get(k, 0) + 1

    for d in corpus:
        mats = " | ".join(m.get("material", "") for p in d["paragraphs"]
                          for m in (p.get("materials_and_quantities") or [])).lower()
        has = {k: bool(re.search(v, mats)) for k, v in PAT.items()}
        if not has["gold"]:
            bump("not a gold synthesis")
            continue
        seed = any(p.get("seed_mediated") for p in d["paragraphs"])
        if seed or (has["aa"] and has["ctab"]):
            route = "Seed-Mediated"
        elif has["nabh4"] and has["toab"]:
            route = "Brust-Schiffrin"
        elif has["eg"] and has["pvp"]:
            route = "Polyol"
        elif has["citrate"] and not any(has[k] for k in ("nabh4", "aa", "eg", "ctab", "toab", "pvp")):
            route = "Turkevich"
        else:
            bump("gold, route ambiguous or outside the four")
            continue

        steps, loose_times = [], []
        for p in d["paragraphs"]:
            for a in p.get("synth_actions") or []:
                c = a.get("conditions") or {}
                t, tm = c.get("temperature"), c.get("time")
                tc = _celsius(t["max_value"], t.get("unit")) if t and t.get("max_value") is not None else None
                mn = _minutes(tm["max_value"], tm.get("unit")) if tm and tm.get("max_value") is not None else None
                if tc is not None:
                    steps.append((tc, mn))
                elif mn is not None:
                    loose_times.append(mn)

        sizes = []
        for p in d["paragraphs"]:
            mi = p.get("morphological_information") or {}
            if mi.get("units") == ["nm"]:
                for s in mi.get("sizes") or []:
                    xs = [float(x) for x in NUM.findall(s)]
                    if xs and 1 <= sum(xs) / len(xs) <= 300:
                        sizes.append(sum(xs) / len(xs))
        if not sizes:
            bump(route + ": no usable size")
            continue

        best = max(steps, key=lambda s: s[0]) if steps else None
        temp = best[0] if best else None
        time = best[1] if best and best[1] is not None else (
            statistics.median(loose_times) if loose_times else None)
        rows.append({"doi": d["doi"], "route": route, "temperature_c": temp, "time_min": time,
                     "size_nm": statistics.median(sizes), "n_size_values": len(sizes)})
        bump(route + ": usable")
    return pd.DataFrame(rows), counts


def in_domain(r):
    _, _, (tlo, thi), _, nominal = ROUTES[r.route]
    return (pd.notna(r.temperature_c) and pd.notna(r.time_min)
            and tlo <= r.temperature_c <= thi and 0.4 * nominal <= r.time_min <= 2.5 * nominal)


def to_model_inputs(real):
    rows = []
    for r in real.itertuples():
        red, stab, (tlo, thi), (plo, phi), nominal = ROUTES[r.route]
        temp = r.temperature_c if pd.notna(r.temperature_c) else (tlo + thi) / 2
        time = r.time_min if pd.notna(r.time_min) else nominal
        rows.append({"Reducer": red, "Stabilizer": stab,
                     "Temperature_C": float(np.clip(temp, tlo, thi)),
                     "Time_min": float(np.clip(time, 0.4 * nominal, 2.5 * nominal)),
                     "pH": (plo + phi) / 2})
    return pd.DataFrame(rows)


def train_models(tr):
    num, cat = ["Temperature_C", "Time_min", "pH"], ["Reducer", "Stabilizer"]
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)]).fit(tr[COLS])

    def enc(d):
        x = pre.transform(d[COLS])
        return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype="float32")

    from xgboost import XGBRegressor
    xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                       random_state=SEED, verbosity=0).fit(enc(tr), tr["Particle_Size_nm"])

    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    tf.keras.utils.set_random_seed(SEED)
    ys = MinMaxScaler().fit(tr[REG])
    c = tr[CLS].values.astype("float32")
    cw = dict(enumerate(class_weight.compute_class_weight("balanced", classes=np.unique(c), y=c)))

    def wmse(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred) * tf.constant([1.0, 1.0, 18.0, 18.0, 2.0]))

    def wbce(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        w = y_true * cw[1] + (1.0 - y_true) * cw[0]
        return K.mean(K.binary_crossentropy(y_true, y_pred) * w)

    def blk(x, u, r):
        return Dropout(r)(BatchNormalization()(Dense(u, activation="relu")(x)))

    X = enc(tr)
    inp = Input(shape=(X.shape[1],))
    h = blk(blk(blk(inp, 1024, 0.5), 512, 0.4), 256, 0.4)
    rr = Dense(len(REG), activation="linear", name="regression_output")(blk(blk(h, 256, 0.4), 128, 0.3))
    cc = Dense(1, activation="sigmoid", name="binary_class_output")(blk(h, 128, 0.3))
    m = Model(inp, [rr, cc])
    m.compile(optimizer=Adam(5e-4), loss={"regression_output": wmse, "binary_class_output": wbce})
    m.fit(X, {"regression_output": ys.transform(tr[REG]).astype("float32"), "binary_class_output": c},
          epochs=300, batch_size=128, validation_split=0.15, verbose=0,
          callbacks=[EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-7)])
    i = REG.index("Particle_Size_nm")
    return {"Keras hybrid": lambda d: ys.inverse_transform(m.predict(enc(d), verbose=0)[0])[:, i],
            "XGBoost": lambda d: xgb.predict(enc(d))}


def score(y, p, routes):
    within = []
    for g in np.unique(routes):
        k = routes == g
        if k.sum() >= 10 and np.std(p[k]) > 0:
            within.append((g, int(k.sum()), float(spearmanr(p[k], y[k]).correlation)))
    return {"n": int(len(y)), "mae": round(float(mean_absolute_error(y, p)), 2),
            "median_abs_error": round(float(np.median(np.abs(y - p))), 2),
            "r2": round(float(r2_score(y, p)), 3),
            "spearman": round(float(spearmanr(p, y).correlation), 3) if np.std(p) > 0 else None,
            "spearman_within_route": [(g, n, round(r, 3)) for g, n, r in within]}


def main():
    real, counts = extract()
    real.to_csv(EXTRACTED_CSV, index=False)
    real["in_domain"] = [in_domain(r) for r in real.itertuples()]

    df = pd.read_csv(DATA_FILE)
    tr, _ = train_test_split(df, test_size=TEST_SIZE, random_state=SEED, stratify=df[CLS])
    models = train_models(tr)
    route_mean = tr.groupby("Reducer")["Particle_Size_nm"].mean()
    red_of = {k: v[0] for k, v in ROUTES.items()}
    models["Lookup (synthetic route mean)"] = lambda d: d["Reducer"].map(route_mean).values
    models["Global mean"] = lambda d: np.full(len(d), tr["Particle_Size_nm"].mean())

    out = {"extraction_counts": counts, "routes": {}, "subsets": {}, "direction_check": {}}
    for g in ROUTES:
        sub = real[real.route == g]
        syn = tr[tr.Reducer == red_of[g]]["Particle_Size_nm"]
        out["routes"][g] = {"n_usable": int(len(sub)), "n_in_domain": int(sub.in_domain.sum()),
                            "real_median_nm": round(float(sub.size_nm.median()), 1) if len(sub) else None,
                            "real_iqr_nm": [round(float(x), 1) for x in sub.size_nm.quantile([.25, .75])] if len(sub) else None,
                            "synthetic_median_nm": round(float(syn.median()), 1)}

    for name, mask in (("in_domain", real.in_domain), ("all_usable_clipped", np.ones(len(real), bool))):
        sub = real[mask].reset_index(drop=True)
        X, y, routes = to_model_inputs(sub), sub.size_nm.values, sub.route.values
        out["subsets"][name] = {m: score(y, np.asarray(f(X), dtype=float), routes) for m, f in models.items()}

    for g, (st, sm) in ASSUMED_SIGN.items():
        sub = real[(real.route == g) & real.in_domain]
        rec = {"n": int(len(sub)), "assumed_sign_temperature": st, "assumed_sign_time": sm}
        if len(sub) >= 10:
            rT = spearmanr(sub.temperature_c, sub.size_nm)
            rt = spearmanr(sub.time_min, sub.size_nm)
            rec.update(rho_temperature=round(float(rT.correlation), 3), p_temperature=round(float(rT.pvalue), 4),
                       rho_time=round(float(rt.correlation), 3), p_time=round(float(rt.pvalue), 4))
        out["direction_check"][g] = rec

    with open("exp_real_data_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
