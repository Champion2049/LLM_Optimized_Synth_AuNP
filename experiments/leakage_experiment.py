"""
Experiment 2 (reviewer comment 2):
Controlled comparison of the SAME architectures trained on two input sets.

  A. "full"          -- the input set the deployed model actually uses:
                        Reducer, Stabilizer, Morphology, Temperature_C, Time_min, pH,
                        Aspect_Ratio, PDI, Zeta_Potential_mV
                        (Morphology, Aspect_Ratio, PDI, Zeta_Potential are synthesis
                         OUTCOMES, so this configuration leaks outcome information.)

  B. "controllable"  -- only parameters a chemist can set before the reaction:
                        Reducer, Stabilizer, Temperature_C, Time_min, pH

Everything else is held fixed: same 80/20 stratified split, same seed, same
architecture, same hyperparameters, same preprocessing.

Reports per-target R^2 (overall and within-route), MAE, RMSE and classification precision, recall,
F1 and ROC-AUC for four model families plus two baselines: a route lookup table and linear regression.

Results for: Section 5.4, Table 9.
Run from anywhere: python experiments/leakage_experiment.py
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

# TensorFlow must be imported before numpy/sklearn on this machine, otherwise the
# native runtime fails to load ("DLL load failed ... _pywrap_tensorflow_internal").
import tensorflow as tf  # noqa: E402  isort:skip

import json  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.utils import class_weight

DATA_FILE = "aunp_synthesis_realistic_v2.csv"
SEED = 42
TEST_SIZE = 0.2

REG_TARGETS = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
               "Targeting_Efficiency", "Cytotoxicity"]
CLS_TARGET = "Successful_Treatment"

INPUT_SETS = {
    "full": ["Reducer", "Stabilizer", "Morphology", "Temperature_C", "Time_min",
             "pH", "Aspect_Ratio", "PDI", "Zeta_Potential_mV"],
    "controllable": ["Reducer", "Stabilizer", "Temperature_C", "Time_min", "pH"],
}


def build_split(df, cols):
    X, y = df[cols], df[REG_TARGETS + [CLS_TARGET]]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y[CLS_TARGET])
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(include=["object"]).columns.tolist()
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    Xtr_p = pre.fit_transform(Xtr)
    Xte_p = pre.transform(Xte)
    if hasattr(Xtr_p, "toarray"):
        Xtr_p, Xte_p = Xtr_p.toarray(), Xte_p.toarray()
    ys = MinMaxScaler()
    ytr_r = ys.fit_transform(ytr[REG_TARGETS])
    ctr = ytr[CLS_TARGET].values.astype("float32")
    cte = yte[CLS_TARGET].values.astype("float32")
    return (Xtr_p.astype("float32"), Xte_p.astype("float32"), ytr_r.astype("float32"),
            yte[REG_TARGETS].values, ctr, cte, ys)


# Route (reducer) of every held-out row, set in main(). Overall R^2 on this dataset is
# dominated by the gap between the four routes, which a four-row lookup table captures
# for free; "r2_within" is the mean R^2 computed separately inside each route, i.e. how
# much of the variation a route lookup cannot see the model actually explains.
ROUTES_TEST = None
RAW_SPLIT = None   # (train_df, test_df) of the raw frame, same partition as build_split


def r2_within(y_true, y_pred):
    """Pooled within-route R^2: 1 - SSE / sum over routes of squared deviations from that
    route's own mean. Zero means no better than knowing the route; pooling avoids blow-ups
    from a route whose target barely varies (Brust-Schiffrin sizes sit near the 2 nm floor)."""
    sst = sum(float(((y_true[ROUTES_TEST == r] - y_true[ROUTES_TEST == r].mean()) ** 2).sum())
              for r in np.unique(ROUTES_TEST))
    return 1.0 - float(((y_true - y_pred) ** 2).sum()) / sst


def reg_metrics(y_true, y_pred):
    return {t: {"r2": round(float(r2_score(y_true[:, i], y_pred[:, i])), 3),
                "r2_within": round(r2_within(y_true[:, i], y_pred[:, i]), 3),
                "mae": round(float(mean_absolute_error(y_true[:, i], y_pred[:, i])), 2),
                "rmse": round(float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))), 2)}
            for i, t in enumerate(REG_TARGETS)}


def cls_metrics(y_true, prob, tau=0.5):
    pred = (prob >= tau).astype(int)
    return {"tau": tau,
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
            "auc": round(float(roc_auc_score(y_true, prob)), 3)}


# --------------------------------------------------------------------------- Keras
def run_keras(d):
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout, Input)
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    tf.keras.utils.set_random_seed(SEED)
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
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
    return reg_metrics(yte_r, ys.inverse_transform(pr)), cls_metrics(cte, pc.ravel())


# --------------------------------------------------------------------- PyTorch nets
def _torch_common(d, model_cls):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(ctr), y=ctr)
    pw = torch.tensor(cw[1] / cw[0], dtype=torch.float32, device=dev)

    Xtr_t = torch.tensor(Xtr, device=dev)
    Xte_t = torch.tensor(Xte, device=dev)
    ytr_t = torch.tensor(ytr_r, device=dev)
    ctr_t = torch.tensor(ctr, device=dev).unsqueeze(1)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t, ctr_t), batch_size=128, shuffle=True)

    model = model_cls(Xtr.shape[1], len(REG_TARGETS)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    crit_r, crit_c = nn.MSELoss(), nn.BCEWithLogitsLoss(pos_weight=pw)

    for _ in range(120):
        model.train()
        for xb, yb, cb in loader:
            opt.zero_grad()
            orr, occ = model(xb)
            (crit_r(orr, yb) * 0.7 + crit_c(occ, cb)).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pr, pc = model(Xte_t)
        pr = ys.inverse_transform(pr.cpu().numpy())
        pc = torch.sigmoid(pc).cpu().numpy().ravel()
    return reg_metrics(yte_r, pr), cls_metrics(cte, pc)


def run_dcn(d):
    import torch
    import torch.nn as nn

    class CrossNet(nn.Module):
        def __init__(self, dim, n):
            super().__init__()
            self.n = n
            self.k = nn.Parameter(torch.randn(n, dim, 1) * 0.01)
            self.b = nn.Parameter(torch.zeros(n, dim))

        def forward(self, x):
            x0, xl = x.unsqueeze(2), x
            for i in range(self.n):
                xw = torch.matmul(xl.unsqueeze(1), self.k[i]).squeeze(1)
                xl = torch.matmul(x0, xw.unsqueeze(2)).squeeze(2) + self.b[i] + xl
            return xl

    class DCN(nn.Module):
        def __init__(self, dim, nreg):
            super().__init__()
            self.cross = CrossNet(dim, 3)
            self.deep = nn.Sequential(
                nn.Linear(dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.25),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.25))
            self.reg = nn.Linear(dim + 128, nreg)
            self.cls = nn.Linear(dim + 128, 1)

        def forward(self, x):
            z = torch.cat([self.cross(x), self.deep(x)], dim=1)
            return self.reg(z), self.cls(z)

    return _torch_common(d, DCN)


def run_mlp(d):
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self, dim, nreg):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.30),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.30))
            self.reg = nn.Linear(128, nreg)
            self.cls = nn.Linear(128, 1)

        def forward(self, x):
            h = self.trunk(x)
            return self.reg(h), self.cls(h)

    return _torch_common(d, MLP)


def run_xgb(d):
    from xgboost import XGBClassifier, XGBRegressor
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    preds = np.column_stack([
        XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                     random_state=SEED, verbosity=0).fit(Xtr, ytr_r[:, i]).predict(Xte)
        for i in range(len(REG_TARGETS))])
    spw = float((ctr == 0).sum() / max((ctr == 1).sum(), 1))
    prob = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                         scale_pos_weight=spw, random_state=SEED,
                         verbosity=0, eval_metric="logloss").fit(Xtr, ctr).predict_proba(Xte)[:, 1]
    return reg_metrics(yte_r, ys.inverse_transform(preds)), cls_metrics(cte, prob)


def make_lookup(cols):
    """Baseline: predict the training-set mean of each target for the record's group.
    The group is the route (reducer; the stabilizer is paired one-to-one with it) and, for
    the full input set, also the observed morphology. No other input is used."""
    keys = ["Reducer"] + (["Morphology"] if "Morphology" in cols else [])

    def run_lookup(d):
        tr, te = RAW_SPLIT
        yte_r, cte = d[3], d[5]
        g = tr.groupby(keys)[REG_TARGETS + [CLS_TARGET]].mean()
        p = te[keys].join(g, on=keys)
        p = p.fillna(tr[REG_TARGETS + [CLS_TARGET]].mean())
        return reg_metrics(yte_r, p[REG_TARGETS].values), cls_metrics(cte, p[CLS_TARGET].values)
    return run_lookup


def run_linear(d):
    """Baseline: ordinary least squares per target, logistic regression for the label."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    pred = LinearRegression().fit(Xtr, ytr_r).predict(Xte)
    prob = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ctr).predict_proba(Xte)[:, 1]
    return reg_metrics(yte_r, ys.inverse_transform(pred)), cls_metrics(cte, prob)


RUNNERS = {"Keras Hybrid": run_keras, "DCN": run_dcn, "MLP": run_mlp, "XGBoost": run_xgb,
           "Linear": run_linear}


def main():
    global ROUTES_TEST, RAW_SPLIT
    df = pd.read_csv(DATA_FILE)
    tr_raw, te_raw = train_test_split(df, test_size=TEST_SIZE, random_state=SEED,
                                      stratify=df[CLS_TARGET])
    RAW_SPLIT = (tr_raw, te_raw)
    ROUTES_TEST = te_raw["Reducer"].values
    out = {}
    for cfg, cols in INPUT_SETS.items():
        d = build_split(df, cols)
        assert np.allclose(d[3], te_raw[REG_TARGETS].values), "raw and encoded splits differ"
        runners = dict(RUNNERS)
        runners["Lookup (route" + (" + morphology" if "Morphology" in cols else "") + ")"] = make_lookup(cols)
        print(f"\n{'='*78}\nINPUT SET: {cfg}  ({len(cols)} raw cols -> {d[0].shape[1]} encoded)\n"
              f"  {', '.join(cols)}\n{'='*78}")
        out[cfg] = {}
        for name, fn in runners.items():
            reg, cls = fn(d)
            out[cfg][name] = {"regression": reg, "classification": cls}
            print(f"\n  {name}")
            print(f"    {'target':26s} {'R2':>7s} {'within':>7s} {'MAE':>8s} {'RMSE':>8s}")
            for t, m in reg.items():
                print(f"    {t:26s} {m['r2']:7.3f} {m['r2_within']:7.3f} {m['mae']:8.2f} {m['rmse']:8.2f}")
            print(f"    mean R2 = {np.mean([m['r2'] for m in reg.values()]):.3f}   "
                  f"mean within-route R2 = {np.mean([m['r2_within'] for m in reg.values()]):.3f}")
            print(f"    cls: P={cls['precision']:.3f} R={cls['recall']:.3f} "
                  f"F1={cls['f1']:.3f} AUC={cls['auc']:.3f}")

    with open("exp2_leakage_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved exp2_leakage_results.json")


if __name__ == "__main__":
    main()
