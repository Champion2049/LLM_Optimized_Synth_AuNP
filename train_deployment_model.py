"""Train and save the model the Streamlit interface serves.

The deployed page used to run the full-input model on the v1 dataset, which asked the user for
four quantities that are synthesis outcomes rather than settable parameters (morphology, aspect
ratio, PDI, zeta potential). This script trains the configuration the paper recommends instead:
the Keras hybrid on the five controllable inputs (Reducer, Stabilizer, Temperature_C, Time_min,
pH) over the v2 dataset, and saves everything the page needs, including the conformal constants
that turn Monte Carlo dropout spread into calibrated intervals.

Protocol matches experiments/uncertainty_mc_dropout.py: an 80/20 stratified split (seed 42), the
80% split again into a fitting part and a 15% calibration part that training never sees.

Writes to deployment_model/:
    model.keras                 trained network (dropout off at inference)
    feature_preprocessor.joblib ColumnTransformer for the five inputs
    regression_target_scaler.joblib
    metadata.json               input options and ranges, conformal q per target, suitability
                                windows fitted on the training split, and held-out metrics

Usage: python train_deployment_model.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.abspath(__file__))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf  # noqa: E402  must precede numpy/sklearn on Windows builds

import json  # noqa: E402
import warnings  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import f1_score, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils import class_weight  # noqa: E402
from tensorflow.keras import backend as K  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # noqa: E402
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input  # noqa: E402
from tensorflow.keras.models import Model  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

from derive_criteria import derive_ranges  # noqa: E402

DATA_FILE = "aunp_synthesis_realistic_v2.csv"
OUT_DIR = "deployment_model"
SEED, TEST_SIZE, CAL_SIZE = 42, 0.2, 0.15
N_PASSES, ALPHA = 100, 0.10
REG = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
       "Targeting_Efficiency", "Cytotoxicity"]
CLS = "Successful_Treatment"
COLS = ["Reducer", "Stabilizer", "Temperature_C", "Time_min", "pH"]
NUM, CAT = ["Temperature_C", "Time_min", "pH"], ["Reducer", "Stabilizer"]


class MCDropout(Dropout):
    """Dropout that stays on at inference, for Monte Carlo sampling."""

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


def build(dim, mc=False):
    D = MCDropout if mc else Dropout

    def blk(x, u, r):
        return D(r)(BatchNormalization()(Dense(u, activation="relu")(x)))

    inp = Input(shape=(dim,))
    h = blk(blk(blk(inp, 1024, 0.5), 512, 0.4), 256, 0.4)
    r = Dense(len(REG), activation="linear", name="regression_output")(blk(blk(h, 256, 0.4), 128, 0.3))
    c = Dense(1, activation="sigmoid", name="binary_class_output")(blk(h, 128, 0.3))
    return Model(inp, [r, c])


def main():
    os.chdir(_ROOT)  # inside main so the page can import build()/MCDropout without side effects
    os.makedirs(OUT_DIR, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    df = pd.read_csv(DATA_FILE)
    tr_all, te = train_test_split(df, test_size=TEST_SIZE, random_state=SEED, stratify=df[CLS])
    fit, cal = train_test_split(tr_all, test_size=CAL_SIZE, random_state=SEED, stratify=tr_all[CLS])

    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    pre.fit(fit[COLS])

    def enc(d):
        x = pre.transform(d[COLS])
        return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype="float32")

    Xf, Xc, Xt = enc(fit), enc(cal), enc(te)
    ys = MinMaxScaler().fit(fit[REG])
    yf = ys.transform(fit[REG]).astype("float32")
    cf = fit[CLS].values.astype("float32")
    cw = dict(enumerate(class_weight.compute_class_weight("balanced", classes=np.unique(cf), y=cf)))

    def wmse(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred) * tf.constant([1.0, 1.0, 18.0, 18.0, 2.0]))

    def wbce(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        w = y_true * cw[1] + (1.0 - y_true) * cw[0]
        return K.mean(K.binary_crossentropy(y_true, y_pred) * w)

    model = build(Xf.shape[1])
    model.compile(optimizer=Adam(5e-4), loss={"regression_output": wmse, "binary_class_output": wbce})
    model.fit(Xf, {"regression_output": yf, "binary_class_output": cf},
              epochs=300, batch_size=128, validation_split=0.15, verbose=0,
              callbacks=[EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
                         ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-7)])

    # Conformal calibration of Monte Carlo dropout spread, on data training never saw.
    mc = build(Xf.shape[1], mc=True)
    mc.set_weights(model.get_weights())

    def passes(X):
        s = np.stack([ys.inverse_transform(mc.predict(X, verbose=0, batch_size=4096)[0])
                      for _ in range(N_PASSES)])
        return s.mean(0), s.std(0)

    mu_c, sd_c = passes(Xc)
    mu_t, sd_t = passes(Xt)
    yc, yt = cal[REG].values, te[REG].values

    reg_t, cls_t = model.predict(Xt, verbose=0)
    det = ys.inverse_transform(reg_t)
    qs, coverage, r2 = {}, {}, {}
    n = len(yc)
    for i, t in enumerate(REG):
        scores = np.abs(yc[:, i] - mu_c[:, i]) / np.maximum(sd_c[:, i], 1e-9)
        q = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))
        lo, hi = mu_t[:, i] - q * sd_t[:, i], mu_t[:, i] + q * sd_t[:, i]
        qs[t] = round(q, 4)
        coverage[t] = round(float(np.mean((yt[:, i] >= lo) & (yt[:, i] <= hi))), 3)
        r2[t] = round(float(r2_score(yt[:, i], det[:, i])), 3)

    meta = {
        "dataset": DATA_FILE,
        "input_features": COLS,
        "numeric_features": NUM,
        "categorical_features": CAT,
        "regression_targets": REG,
        "class_target": CLS,
        "n_fit": len(fit), "n_cal": len(cal), "n_test": len(te),
        "alpha": ALPHA, "mc_passes": N_PASSES,
        "conformal_q": qs,
        "calibrated_coverage_test": coverage,
        "test_r2": r2,
        "test_f1": round(float(f1_score(te[CLS].values, (cls_t.ravel() > 0.5).astype(int))), 3),
        "suitability_windows_train_split": {k: list(v) for k, v in derive_ranges(tr_all).items()},
        "categorical_options": {c: sorted(df[c].dropna().unique().tolist()) for c in CAT},
        "numeric_ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())]
                           for c in NUM},
    }
    model.save(os.path.join(OUT_DIR, "model.keras"))
    joblib.dump(pre, os.path.join(OUT_DIR, "feature_preprocessor.joblib"))
    joblib.dump(ys, os.path.join(OUT_DIR, "regression_target_scaler.joblib"))
    with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: meta[k] for k in
                      ("test_r2", "test_f1", "conformal_q", "calibrated_coverage_test",
                       "suitability_windows_train_split")}, indent=2))
    print(f"\nsaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
