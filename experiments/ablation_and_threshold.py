"""
Experiment 4: ablation of the Keras hybrid model, plus a decision-threshold sweep of its
classification head. Same split, seed, preprocessing and training protocol as exp2, so the
"full" row here is directly comparable to the Keras Hybrid / full row of Table 5.

Results for: Section 5.5 and 5.6, Tables 10 and 11.
Run from anywhere: python experiments/ablation_and_threshold.py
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
from sklearn.metrics import (f1_score, precision_score, r2_score,  # noqa: E402
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils import class_weight  # noqa: E402
from tensorflow.keras import backend as K  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # noqa: E402
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input  # noqa: E402
from tensorflow.keras.models import Model  # noqa: E402
from tensorflow.keras.optimizers import SGD, Adam  # noqa: E402

DATA_FILE = "aunp_synthesis_realistic_v2.csv"
SEED, TEST_SIZE = 42, 0.2
REG = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
       "Targeting_Efficiency", "Cytotoxicity"]
CLS = "Successful_Treatment"
COLS = ["Reducer", "Stabilizer", "Morphology", "Temperature_C", "Time_min",
        "pH", "Aspect_Ratio", "PDI", "Zeta_Potential_mV"]


def prep():
    df = pd.read_csv(DATA_FILE)
    X, y = df[COLS], df[REG + [CLS]]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y[CLS])
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(include=["object"]).columns.tolist()
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    A, B = pre.fit_transform(Xtr), pre.transform(Xte)
    if hasattr(A, "toarray"):
        A, B = A.toarray(), B.toarray()
    ys = MinMaxScaler()
    return (A.astype("float32"), B.astype("float32"),
            ys.fit_transform(ytr[REG]).astype("float32"), yte[REG].values,
            ytr[CLS].values.astype("float32"), yte[CLS].values.astype("float32"), ys)


def build_and_fit(d, *, batchnorm=True, dropout=True, weighted=True,
                  multitask=True, deep_trunk=True, optimizer="adam"):
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    tf.keras.utils.set_random_seed(SEED)
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(ctr), y=ctr)
    cwd = dict(enumerate(cw))
    w_vec = [1.0, 1.0, 18.0, 18.0, 2.0] if weighted else [1.0] * 5

    def wmse(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred) * tf.constant(w_vec))

    def wbce(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        w = y_true * cwd[1] + (1.0 - y_true) * cwd[0]
        return K.mean(K.binary_crossentropy(y_true, y_pred) * w)

    def blk(x, units, rate):
        x = Dense(units, activation="relu")(x)
        if batchnorm:
            x = BatchNormalization()(x)
        if dropout:
            x = Dropout(rate)(x)
        return x

    inp = Input(shape=(Xtr.shape[1],))
    if deep_trunk:
        h = blk(blk(blk(inp, 1024, 0.5), 512, 0.4), 256, 0.4)
    else:
        h = blk(inp, 256, 0.4)
    r = blk(blk(h, 256, 0.4), 128, 0.3)
    r = Dense(len(REG), activation="linear", name="regression_output")(r)

    opt = Adam(5e-4) if optimizer == "adam" else SGD(5e-4, momentum=0.9)
    cb = [EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
          ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-7)]

    if multitask:
        c = blk(h, 128, 0.3)
        c = Dense(1, activation="sigmoid", name="binary_class_output")(c)
        m = Model(inp, [r, c])
        m.compile(optimizer=opt,
                  loss={"regression_output": wmse, "binary_class_output": wbce})
        m.fit(Xtr, {"regression_output": ytr_r, "binary_class_output": ctr},
              epochs=300, batch_size=128, validation_split=0.15, verbose=0, callbacks=cb)
        pr, pc = m.predict(Xte, verbose=0)
        pc = pc.ravel()
    else:
        m = Model(inp, r)
        m.compile(optimizer=opt, loss=wmse)
        m.fit(Xtr, ytr_r, epochs=300, batch_size=128, validation_split=0.15,
              verbose=0, callbacks=cb)
        pr, pc = m.predict(Xte, verbose=0), None

    pr = ys.inverse_transform(pr)
    r2 = [float(r2_score(yte_r[:, i], pr[:, i])) for i in range(len(REG))]
    K.clear_session()
    return r2, pc


CONFIGS = [
    ("Full model", {}),
    ("Remove Batch Normalization", {"batchnorm": False}),
    ("Remove Dropout", {"dropout": False}),
    ("Remove target loss weighting", {"weighted": False}),
    ("Remove classification head", {"multitask": False}),
    ("Single-layer shared trunk", {"deep_trunk": False}),
    ("Replace Adam with SGD", {"optimizer": "sgd"}),
]

if __name__ == "__main__":
    d = prep()
    out, full_prob = {}, None
    for name, kw in CONFIGS:
        r2, pc = build_and_fit(d, **kw)
        out[name] = {"per_target": [round(v, 3) for v in r2],
                     "mean_r2": round(float(np.mean(r2)), 3)}
        if name == "Full model":
            full_prob = pc
        print(f"{name:32s} mean R2 = {out[name]['mean_r2']:.3f}   "
              + " ".join(f"{v:.3f}" for v in r2), flush=True)

    print("\nDecision-threshold sweep, full model classification head:")
    cte = d[5]
    sweep = {}
    for tau in [0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]:
        pred = (full_prob >= tau).astype(int)
        sweep[f"{tau:.2f}"] = {
            "precision": round(float(precision_score(cte, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(cte, pred, zero_division=0)), 3),
            "f1": round(float(f1_score(cte, pred, zero_division=0)), 3)}
        print(f"    tau={tau:.2f}  P={sweep[f'{tau:.2f}']['precision']:.3f}  "
              f"R={sweep[f'{tau:.2f}']['recall']:.3f}  "
              f"F1={sweep[f'{tau:.2f}']['f1']:.3f}", flush=True)
    auc = round(float(roc_auc_score(cte, full_prob)), 3)
    print(f"    ROC-AUC = {auc}")

    # confusion matrix at the default threshold
    pred = (full_prob >= 0.5).astype(int)
    tp = int(((pred == 1) & (cte == 1)).sum()); fp = int(((pred == 1) & (cte == 0)).sum())
    fn = int(((pred == 0) & (cte == 1)).sum()); tn = int(((pred == 0) & (cte == 0)).sum())
    print(f"    confusion @0.50: TP={tp} FP={fp} FN={fn} TN={tn}")

    json.dump({"ablation": out, "threshold_sweep": sweep, "auc": auc,
               "confusion_at_0.5": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}},
              open("exp4_ablation_results.json", "w"), indent=2)
    print("\nSaved exp4_ablation_results.json")
