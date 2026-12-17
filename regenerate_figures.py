"""
Regenerate every figure the manuscript reports, from the corrected configuration.

Why this exists
---------------
The manuscript's regression tables were recomputed after a target-set correction: zeta
potential is a model INPUT, not a regression target, and the five targets are particle
size, particle width, drug loading efficiency, targeting efficiency and cytotoxicity. The
figures shipped with earlier drafts predate that correction, so they no longer match the
tables. This script rebuilds them under exactly the protocol the manuscript describes.

Outputs (written to ./figures/):
    corr_matrix.jpg   Pearson correlation over the numerical columns
    r2_hybrid.jpg     predicted vs. true, five targets, Keras hybrid
    r2_dcn.jpg        ... DCN
    r2_mlp.jpg        ... MLP
    r2_xgboost.jpg    ... XGBoost
    cm_hybrid.jpg     treatment-success confusion matrix, Keras hybrid
    cm_dcn.jpg        ... DCN
    cm_mlp.jpg        ... MLP

Protocol: 80/20 stratified split on Successful_Treatment, seed 42, the nine-column input
set of Table 1 (Stage 1 + Stage 2), fixed hyperparameters, no per-model search.

Run:
    python regenerate_figures.py
"""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# TensorFlow must be imported before numpy/sklearn on some Windows builds, otherwise the
# native runtime fails to load ("DLL load failed ... _pywrap_tensorflow_internal").
import tensorflow as tf  # noqa: E402  isort:skip

import warnings  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.utils import class_weight  # noqa: E402

DATA_FILE = "aunp_synthesis_realistic_v2.csv"
OUT_DIR = "figures"
SEED, TEST_SIZE = 42, 0.2

REG = ["Particle_Size_nm", "Particle_Width_nm", "Drug_Loading_Efficiency",
       "Targeting_Efficiency", "Cytotoxicity"]
PRETTY = ["Particle size (nm)", "Particle width (nm)", "Drug loading (%)",
          "Targeting eff. (%)", "Cytotoxicity (%)"]
CLS = "Successful_Treatment"
INPUTS = ["Reducer", "Stabilizer", "Morphology", "Temperature_C", "Time_min",
          "pH", "Aspect_Ratio", "PDI", "Zeta_Potential_mV"]


def prepare(df):
    X, y = df[INPUTS], df[REG + [CLS]]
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


def keras_model(d, multitask=True):
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    tf.keras.utils.set_random_seed(SEED)
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(ctr), y=ctr)
    cwd = dict(enumerate(cw))

    def wmse(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred)
                              * tf.constant([1.0, 1.0, 18.0, 18.0, 2.0]))

    def wbce(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        w = y_true * cwd[1] + (1.0 - y_true) * cwd[0]
        return K.mean(K.binary_crossentropy(y_true, y_pred) * w)

    def blk(x, u, r):
        return Dropout(r)(BatchNormalization()(Dense(u, activation="relu")(x)))

    inp = Input(shape=(Xtr.shape[1],))
    h = blk(blk(blk(inp, 1024, 0.5), 512, 0.4), 256, 0.4)
    r = Dense(len(REG), activation="linear", name="regression_output")(blk(blk(h, 256, 0.4), 128, 0.3))
    c = Dense(1, activation="sigmoid", name="binary_class_output")(blk(h, 128, 0.3))
    m = Model(inp, [r, c])
    m.compile(optimizer=Adam(5e-4),
              loss={"regression_output": wmse, "binary_class_output": wbce})
    m.fit(Xtr, {"regression_output": ytr_r, "binary_class_output": ctr},
          epochs=300, batch_size=128, validation_split=0.15, verbose=0,
          callbacks=[EarlyStopping(monitor="val_loss", patience=40, restore_best_weights=True),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-7)])
    pr, pc = m.predict(Xte, verbose=0)
    K.clear_session()
    return ys.inverse_transform(pr), pc.ravel()


def torch_model(d, kind):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(ctr), y=ctr)
    pw = torch.tensor(cw[1] / cw[0], dtype=torch.float32, device=dev)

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

    class Net(nn.Module):
        def __init__(self, dim, nreg, dcn):
            super().__init__()
            self.dcn = dcn
            self.cross = CrossNet(dim, 3) if dcn else None
            self.deep = nn.Sequential(
                nn.Linear(dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.25 if dcn else 0.30),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.25 if dcn else 0.30))
            out = dim + 128 if dcn else 128
            self.reg, self.cls = nn.Linear(out, nreg), nn.Linear(out, 1)

        def forward(self, x):
            z = torch.cat([self.cross(x), self.deep(x)], 1) if self.dcn else self.deep(x)
            return self.reg(z), self.cls(z)

    Xtr_t = torch.tensor(Xtr, device=dev)
    loader = DataLoader(TensorDataset(Xtr_t, torch.tensor(ytr_r, device=dev),
                                      torch.tensor(ctr, device=dev).unsqueeze(1)),
                        batch_size=128, shuffle=True)
    m = Net(Xtr.shape[1], len(REG), kind == "dcn").to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    lr_, lc_ = nn.MSELoss(), nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(120):
        m.train()
        for xb, yb, cb in loader:
            opt.zero_grad()
            orr, occ = m(xb)
            (lr_(orr, yb) * 0.7 + lc_(occ, cb)).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        pr, pc = m(torch.tensor(Xte, device=dev))
    return ys.inverse_transform(pr.cpu().numpy()), torch.sigmoid(pc).cpu().numpy().ravel()


def xgb_model(d):
    from xgboost import XGBClassifier, XGBRegressor
    Xtr, Xte, ytr_r, yte_r, ctr, cte, ys = d
    pr = np.column_stack([
        XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                     random_state=SEED, verbosity=0).fit(Xtr, ytr_r[:, i]).predict(Xte)
        for i in range(len(REG))])
    spw = float((ctr == 0).sum() / max((ctr == 1).sum(), 1))
    pc = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                       scale_pos_weight=spw, random_state=SEED, verbosity=0,
                       eval_metric="logloss").fit(Xtr, ctr).predict_proba(Xte)[:, 1]
    return ys.inverse_transform(pr), pc


def plot_r2(y_true, y_pred, title, path):
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for i, ax in enumerate(axes):
        ax.scatter(y_true[:, i], y_pred[:, i], s=4, alpha=0.25, edgecolors="none")
        lo = min(y_true[:, i].min(), y_pred[:, i].min())
        hi = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"{PRETTY[i]}\n$R^2$ = {r2_score(y_true[:, i], y_pred[:, i]):.3f}",
                     fontsize=10)
        ax.set_xlabel("true", fontsize=9)
        if i == 0:
            ax.set_ylabel("predicted", fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def plot_cm(y_true, prob, title, path):
    cm = confusion_matrix(y_true, (prob >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=["Unsuccessful", "Successful"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(f"Predicted label   (FP={fp}, FN={fn})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, f"[TN={tn} FP={fp} FN={fn} TP={tp}]")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_FILE)

    # Correlation over the numerical columns: the six numerical inputs, the five
    # regression targets and the success label. The one-hot categoricals are excluded
    # deliberately; 13 binary indicator columns crowd the plot without adding a
    # relationship the manuscript discusses.
    enc = df.drop(columns=["Precursor", "Reducer", "Stabilizer", "Morphology"])
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(enc.corr().values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(enc.columns)))
    ax.set_xticklabels(enc.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(enc.columns)))
    ax.set_yticklabels(enc.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation, numerical columns of the AuNP dataset", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "corr_matrix.jpg"), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(OUT_DIR, "corr_matrix.jpg"))

    d = prepare(df)
    yte_r, cte = d[3], d[5]

    SHORT = {"hybrid": "Keras hybrid", "dcn": "Deep Cross Network", "mlp": "MLP baseline"}
    runs = [
        ("hybrid", "Keras hybrid multi-task model", lambda: keras_model(d)),
        ("dcn", "Deep Cross Network", lambda: torch_model(d, "dcn")),
        ("mlp", "MLP baseline", lambda: torch_model(d, "mlp")),
        ("xgboost", "XGBoost baseline", lambda: xgb_model(d)),
    ]
    for tag, title, fn in runs:
        pr, pc = fn()
        plot_r2(yte_r, pr, title, os.path.join(OUT_DIR, f"r2_{tag}.jpg"))
        if tag != "xgboost":
            plot_cm(cte, pc, SHORT[tag],
                    os.path.join(OUT_DIR, f"cm_{tag}.jpg"))

    print("\nAll figures written to ./%s/ . Copy them into the manuscript source." % OUT_DIR)


if __name__ == "__main__":
    main()
