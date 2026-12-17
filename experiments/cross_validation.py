"""
Experiment 3: 5-fold stratified cross-validation of the Keras hybrid model, run for
both input sets so the leakage gap can be reported with a spread rather than a single
split. Protocol is identical to exp2 in every respect except the partitioning.

Results for: Section 5.3, Table 8.
Run from anywhere: python experiments/cross_validation.py
"""
import os as _os
import sys as _sys

# Run from the repository root regardless of where this script is invoked from, so the
# relative paths to the dataset and to recommender.py resolve.
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_os.chdir(_ROOT)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf  # noqa: E402  must precede numpy/sklearn on this machine

import json  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import f1_score, r2_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils import class_weight  # noqa: E402
from tensorflow.keras import backend as K  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # noqa: E402
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input  # noqa: E402
from tensorflow.keras.models import Model  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402

DATA_FILE = "aunp_synthesis_realistic_v2.csv"
SEED = 42
N_SPLITS = 5

REG_TARGETS = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
               "Targeting_Efficiency", "Cytotoxicity"]
CLS_TARGET = "Successful_Treatment"

INPUT_SETS = {
    "full": ["Reducer", "Stabilizer", "Morphology", "Temperature_C", "Time_min",
             "pH", "Aspect_Ratio", "PDI", "Zeta_Potential_mV"],
    "controllable": ["Reducer", "Stabilizer", "Temperature_C", "Time_min", "pH"],
}


def fit_fold(Xtr_raw, Xte_raw, ytr, yte):
    num = Xtr_raw.select_dtypes(include=np.number).columns.tolist()
    cat = Xtr_raw.select_dtypes(include=["object"]).columns.tolist()
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    Xtr = pre.fit_transform(Xtr_raw)
    Xte = pre.transform(Xte_raw)
    if hasattr(Xtr, "toarray"):
        Xtr, Xte = Xtr.toarray(), Xte.toarray()
    Xtr, Xte = Xtr.astype("float32"), Xte.astype("float32")

    ys = MinMaxScaler()
    ytr_r = ys.fit_transform(ytr[REG_TARGETS]).astype("float32")
    ctr = ytr[CLS_TARGET].values.astype("float32")
    cte = yte[CLS_TARGET].values.astype("float32")

    tf.keras.utils.set_random_seed(SEED)
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(ctr), y=ctr)
    cwd = dict(enumerate(cw))

    def wmse(y_true, y_pred):
        w = tf.constant([1.0, 1.0, 18.0, 18.0, 2.0])
        return tf.reduce_mean(tf.square(y_true - y_pred) * w)

    def wbce(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        w = y_true * cwd[1] + (1.0 - y_true) * cwd[0]
        return K.mean(K.binary_crossentropy(y_true, y_pred) * w)

    inp = Input(shape=(Xtr.shape[1],))
    h = Dropout(0.5)(BatchNormalization()(Dense(1024, activation="relu")(inp)))
    h = Dropout(0.4)(BatchNormalization()(Dense(512, activation="relu")(h)))
    h = Dropout(0.4)(BatchNormalization()(Dense(256, activation="relu")(h)))
    r = Dropout(0.4)(BatchNormalization()(Dense(256, activation="relu")(h)))
    r = Dropout(0.3)(BatchNormalization()(Dense(128, activation="relu")(r)))
    r = Dense(len(REG_TARGETS), activation="linear", name="regression_output")(r)
    c = Dropout(0.3)(BatchNormalization()(Dense(128, activation="relu")(h)))
    c = Dense(1, activation="sigmoid", name="binary_class_output")(c)

    m = Model(inp, [r, c])
    m.compile(optimizer=Adam(5e-4),
              loss={"regression_output": wmse, "binary_class_output": wbce})
    m.fit(Xtr, {"regression_output": ytr_r, "binary_class_output": ctr},
          epochs=300, batch_size=128, validation_split=0.15, verbose=0,
          callbacks=[EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-7)])

    pr, pc = m.predict(Xte, verbose=0)
    pr = ys.inverse_transform(pr)
    yte_r = yte[REG_TARGETS].values
    out = {t: float(r2_score(yte_r[:, i], pr[:, i])) for i, t in enumerate(REG_TARGETS)}
    out["_f1"] = float(f1_score(cte, (pc.ravel() >= 0.5).astype(int), zero_division=0))
    out["_auc"] = float(roc_auc_score(cte, pc.ravel()))
    K.clear_session()
    return out


def main():
    df = pd.read_csv(DATA_FILE)
    y = df[REG_TARGETS + [CLS_TARGET]]
    results = {}
    for cfg, cols in INPUT_SETS.items():
        X = df[cols]
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        folds = []
        for k, (tr, te) in enumerate(skf.split(X, y[CLS_TARGET]), 1):
            res = fit_fold(X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te])
            folds.append(res)
            print(f"[{cfg}] fold {k}/{N_SPLITS}  "
                  + "  ".join(f"{t[:12]}={res[t]:.3f}" for t in REG_TARGETS)
                  + f"  F1={res['_f1']:.3f}", flush=True)
        summary = {}
        for key in REG_TARGETS + ["_f1", "_auc"]:
            vals = [f[key] for f in folds]
            summary[key] = {"mean": round(float(np.mean(vals)), 3),
                            "sd": round(float(np.std(vals, ddof=1)), 3)}
        mean_r2 = [np.mean([f[t] for t in REG_TARGETS]) for f in folds]
        summary["_mean_r2"] = {"mean": round(float(np.mean(mean_r2)), 3),
                               "sd": round(float(np.std(mean_r2, ddof=1)), 3)}
        results[cfg] = {"folds": folds, "summary": summary}
        print(f"\n[{cfg}] SUMMARY")
        for key in REG_TARGETS + ["_mean_r2", "_f1", "_auc"]:
            print(f"    {key:24s} {summary[key]['mean']:.3f} +/- {summary[key]['sd']:.3f}")
        print(flush=True)

    with open("exp3_cv_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved exp3_cv_results.json")


if __name__ == "__main__":
    main()
