"""
Predictive uncertainty for the recommended (controllable-input) Keras model, by Monte Carlo
dropout with a split-conformal calibration step.

Protocol
--------
1. Same 80/20 stratified split as every other experiment (seed 42). The 80% is split again
   into a fitting part (85%) and a calibration part (15%) that training never touches.
2. The Keras hybrid is trained on the five controllable inputs with the usual protocol.
3. Its weights are copied into an identical network whose dropout layers stay active at
   inference while batch normalization stays in inference mode (calling the original model
   with training=True would also switch batch norm to batch statistics, which is wrong).
   T = 100 stochastic passes give a mean and a standard deviation per prediction.
4. Raw MC intervals (5th-95th percentile of the passes) are reported as they are. They are
   then calibrated: on the calibration part, the score |y - mean| / std is computed and its
   conformal 90% quantile q sets the interval mean +- q * std. Coverage and width are
   reported on the held-out test split, which played no part in fitting or calibration.
5. The link to the recommender: for each test record and each windowed property, the
   in-window decision is "confident" when the calibrated interval lies entirely inside or
   entirely outside the window, and "uncertain" when it straddles a boundary. We report how
   often each happens and how often the point decision is right in each group.

Results for: Section 5.x (uncertainty), table tab:uncertainty.
Run from anywhere: python experiments/uncertainty_mc_dropout.py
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
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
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
SEED, TEST_SIZE, CAL_SIZE = 42, 0.2, 0.15
N_PASSES = 100
ALPHA = 0.10
REG = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
       "Targeting_Efficiency", "Cytotoxicity"]
CLS = "Successful_Treatment"
COLS = ["Reducer", "Stabilizer", "Temperature_C", "Time_min", "pH"]


class MCDropout(Dropout):
    """Dropout that stays on at inference."""

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


def build(dim, mc):
    D = MCDropout if mc else Dropout

    def blk(x, u, r):
        return D(r)(BatchNormalization()(Dense(u, activation="relu")(x)))

    inp = Input(shape=(dim,))
    h = blk(blk(blk(inp, 1024, 0.5), 512, 0.4), 256, 0.4)
    r = Dense(len(REG), activation="linear", name="regression_output")(blk(blk(h, 256, 0.4), 128, 0.3))
    c = Dense(1, activation="sigmoid", name="binary_class_output")(blk(h, 128, 0.3))
    return Model(inp, [r, c])


def main():
    tf.keras.utils.set_random_seed(SEED)
    df = pd.read_csv(DATA_FILE)
    tr_all, te = train_test_split(df, test_size=TEST_SIZE, random_state=SEED, stratify=df[CLS])
    fit, cal = train_test_split(tr_all, test_size=CAL_SIZE, random_state=SEED, stratify=tr_all[CLS])

    num = ["Temperature_C", "Time_min", "pH"]
    cat = ["Reducer", "Stabilizer"]
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    def enc(d):
        x = pre.transform(d[COLS])
        return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype="float32")

    pre.fit(fit[COLS])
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

    m = build(Xf.shape[1], mc=False)
    m.compile(optimizer=Adam(5e-4), loss={"regression_output": wmse, "binary_class_output": wbce})
    m.fit(Xf, {"regression_output": yf, "binary_class_output": cf},
          epochs=300, batch_size=128, validation_split=0.15, verbose=0,
          callbacks=[EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-7)])

    det = ys.inverse_transform(m.predict(Xt, verbose=0)[0])
    mc = build(Xf.shape[1], mc=True)
    mc.set_weights(m.get_weights())

    def passes(X):
        s = np.stack([ys.inverse_transform(mc.predict(X, verbose=0, batch_size=4096)[0])
                      for _ in range(N_PASSES)])
        return s.mean(0), s.std(0), np.percentile(s, 5, axis=0), np.percentile(s, 95, axis=0)

    mu_c, sd_c, _, _ = passes(Xc)
    mu_t, sd_t, lo_raw, hi_raw = passes(Xt)
    yc, yt = cal[REG].values, te[REG].values
    routes = te["Reducer"].values
    windows = derive_ranges(tr_all)   # same windows the paper reports: train split only

    out = {"n_fit": len(fit), "n_cal": len(cal), "n_test": len(te), "passes": N_PASSES,
           "alpha": ALPHA, "targets": {}}
    print(f"{'target':26s}{'R2 det':>8s}{'R2 MC':>7s}{'raw cov':>9s}{'cal cov':>9s}"
          f"{'width':>8s}{'rho':>6s}{'uncert%':>9s}{'acc conf':>9s}{'acc unc':>8s}")
    for i, t in enumerate(REG):
        n = len(yc)
        scores = np.abs(yc[:, i] - mu_c[:, i]) / np.maximum(sd_c[:, i], 1e-9)
        q = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))
        lo, hi = mu_t[:, i] - q * sd_t[:, i], mu_t[:, i] + q * sd_t[:, i]
        raw_cov = float(np.mean((yt[:, i] >= lo_raw[:, i]) & (yt[:, i] <= hi_raw[:, i])))
        cal_cov = float(np.mean((yt[:, i] >= lo) & (yt[:, i] <= hi)))
        rho = float(spearmanr(sd_t[:, i], np.abs(yt[:, i] - mu_t[:, i])).correlation)

        wl, wh = windows[t]
        truth_in = (yt[:, i] >= wl) & (yt[:, i] <= wh)
        pred_in = (mu_t[:, i] >= wl) & (mu_t[:, i] <= wh)
        conf_in = (lo >= wl) & (hi <= wh)
        conf_out = (hi < wl) | (lo > wh)
        confident = conf_in | conf_out
        acc_conf = float(np.mean(pred_in[confident] == truth_in[confident])) if confident.any() else float("nan")
        acc_unc = float(np.mean(pred_in[~confident] == truth_in[~confident])) if (~confident).any() else float("nan")

        r = {"r2_deterministic": round(float(r2_score(yt[:, i], det[:, i])), 3),
             "r2_mc_mean": round(float(r2_score(yt[:, i], mu_t[:, i])), 3),
             "raw_mc_coverage": round(raw_cov, 3),
             "raw_mc_mean_width": round(float(np.mean(hi_raw[:, i] - lo_raw[:, i])), 2),
             "conformal_q": round(q, 2),
             "calibrated_coverage": round(cal_cov, 3),
             "calibrated_mean_width": round(float(np.mean(hi - lo)), 2),
             "calibrated_coverage_min_route": round(float(min(
                 np.mean((yt[routes == g, i] >= lo[routes == g]) & (yt[routes == g, i] <= hi[routes == g]))
                 for g in np.unique(routes))), 3),
             "spearman_sd_vs_abs_error": round(rho, 3),
             "window": list(windows[t]),
             "share_uncertain": round(float(np.mean(~confident)), 3),
             "decision_accuracy_confident": round(acc_conf, 3),
             "decision_accuracy_uncertain": round(acc_unc, 3)}
        out["targets"][t] = r
        print(f"{t:26s}{r['r2_deterministic']:8.3f}{r['r2_mc_mean']:7.3f}{raw_cov:9.3f}{cal_cov:9.3f}"
              f"{r['calibrated_mean_width']:8.2f}{rho:6.2f}{100 * r['share_uncertain']:8.1f}%"
              f"{acc_conf:9.3f}{acc_unc:8.3f}")

    with open("exp_uncertainty_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved exp_uncertainty_results.json")


if __name__ == "__main__":
    main()
