"""Predict-and-optimize page.

Serves the controllable-input model: the five parameters a chemist sets before the reaction
(reducer, stabilizer, temperature, time, pH). The earlier version of this page asked for
morphology, aspect ratio, PDI and zeta potential as well, which are outcomes of a synthesis and
cannot be supplied for a particle that has not been made yet.

Each prediction carries a conformally calibrated interval from Monte Carlo dropout, and an
in-window verdict is marked uncertain when that interval straddles a window boundary.
Artifacts come from deployment_model/, written by train_deployment_model.py.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from PIL import Image  # noqa: F401  initialise PIL before TensorFlow; see the note in Home.py
import tensorflow as tf  # noqa: F401,E402  must precede numpy/sklearn on this Windows build

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from tensorflow.keras.models import load_model  # noqa: E402

# Optional dependency for the detailed-explanation layer only. The recommendations
# themselves are fully deterministic, so a missing install must not break the page.
try:
    import google.generativeai as _text_backend
    _TEXT_BACKEND_AVAILABLE = True
except ImportError:
    _text_backend = None
    _TEXT_BACKEND_AVAILABLE = False

# --- Deterministic recommender (the source of truth for advice) ---
# recommender.py lives in the project root; ensure it is importable when this page is run
# from the Pages/ subdirectory by Streamlit.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recommender  # noqa: E402
import theme  # noqa: E402
from train_deployment_model import build as build_network  # noqa: E402

# --- Page Configuration (Set this FIRST) ---
st.set_page_config(
    page_title="AuNP Synthesis Predictor & Optimizer",
    layout="wide",
    initial_sidebar_state="expanded"
)
theme.apply_base_style()

# --- Load environment variables and (optionally) configure the explanation backend ---
load_dotenv()
EXPLAIN_API_KEY = os.environ.get("API_KEY")
if EXPLAIN_API_KEY and _TEXT_BACKEND_AVAILABLE:
    _text_backend.configure(api_key=EXPLAIN_API_KEY)

# --- Configuration ---
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "deployment_model")
MC_PASSES = 100  # stochastic forward passes per prediction

REGRESSION_TARGETS = [
    'Particle_Size_nm', 'Particle_Width_nm', 'Drug_Loading_Efficiency',
    'Targeting_Efficiency', 'Cytotoxicity'
]
BINARY_CLASS_TARGET = 'Successful_Treatment'

PROPERTY_NOTES = {
    'Particle_Size_nm': "Data-derived from successful syntheses (5th-95th pctile). Small sizes dominate success here, consistent with efficient tumor penetration and uptake.",
    'Particle_Width_nm': "Data-derived from successful syntheses (5th-95th pctile). Tracks the small, near-isotropic particles associated with successful treatment.",
    'Drug_Loading_Efficiency': "Data-derived from successful syntheses (5th-95th pctile). A tight loading window: too low under-doses, too high destabilizes the carrier.",
    'Targeting_Efficiency': "Data-derived from successful syntheses (5th-95th pctile). Sufficient targeting to concentrate drug at the tumor while limiting systemic exposure.",
    'Cytotoxicity': "Data-derived from successful syntheses (5th-95th pctile). A controlled therapeutic window; high values track off-target toxicity and failed treatment.",
}

# The other two use-cases have no matching success label in this dataset, so their ranges are
# literature-based targets and are not validated here.
LITERATURE_CRITERIA = {
    "Targeted Drug Delivery (Systemic)": {
        'Particle_Size_nm': {'ideal_range': (20, 80), 'description': "Balances circulation time with the ability to extravasate into target tissues."},
        'Particle_Width_nm': {'ideal_range': (10, 40), 'description': "Ensures stability and appropriate aspect ratio for circulation."},
        'Drug_Loading_Efficiency': {'ideal_range': (80, 100), 'description': "Maximizes the therapeutic payload to reduce the required dose."},
        'Targeting_Efficiency': {'ideal_range': (85, 100), 'description': "Crucial for minimizing systemic toxicity and engaging specific cell receptors."},
        'Cytotoxicity': {'ideal_range': (5, 20), 'description': "The nanoparticle itself should be non-toxic; toxicity should come from the drug payload."}
    },
    "Bio-imaging Contrast Agent": {
        'Particle_Size_nm': {'ideal_range': (5, 40), 'description': "Small size for good distribution and renal clearance, while providing a strong optical signal."},
        'Particle_Width_nm': {'ideal_range': (2, 20), 'description': "Appropriate dimensions for plasmon resonance and stability."},
        'Drug_Loading_Efficiency': {'ideal_range': (0, 100), 'description': "Not a primary concern unless used for theranostics (therapy plus diagnostics)."},
        'Targeting_Efficiency': {'ideal_range': (60, 100), 'description': "Important for highlighting specific tissues or cell types."},
        'Cytotoxicity': {'ideal_range': (0, 10), 'description': "Must be extremely low to be considered a safe diagnostic agent."}
    }
}
VALIDATED_USE_CASE = "Cancer Treatment (General)"


# ==============================================================================
# --- Resource Loading ---
# ==============================================================================
@st.cache_resource
def load_resources(model_dir):
    """Load the trained network, its preprocessing, and a Monte Carlo twin sharing its weights."""
    res = {"model": None, "mc_model": None, "preprocessor": None, "scaler": None,
           "meta": None, "errors": []}
    try:
        with open(os.path.join(model_dir, "metadata.json")) as f:
            res["meta"] = json.load(f)
    except Exception as e:
        res["errors"].append(
            f"Could not read {model_dir}/metadata.json ({e}). Run `python train_deployment_model.py` first.")
        return res
    try:
        # joblib.load runs pickle: these two files are written by this repo's own
        # train_deployment_model.py, never fetched from elsewhere.
        res["preprocessor"] = joblib.load(os.path.join(model_dir, "feature_preprocessor.joblib"))
        res["scaler"] = joblib.load(os.path.join(model_dir, "regression_target_scaler.joblib"))
        model = load_model(os.path.join(model_dir, "model.keras"), compile=False)
        res["model"] = model
        mc = build_network(model.input_shape[1], mc=True)  # dropout stays on at inference
        mc.set_weights(model.get_weights())
        res["mc_model"] = mc
    except Exception as e:
        res["errors"].append(f"Could not load the model artifacts: {e}")
    return res


# ==============================================================================
# --- Text-generation helper (used only by the optional detailed-explanation layer) ---
#     The chemistry comes from the deterministic recommender, never from here.
# ==============================================================================
def generate_text(prompt, max_retries=3, initial_delay=1.0):
    """Turn a prompt into text via the explanation backend, with retry logic."""
    if not _TEXT_BACKEND_AVAILABLE:
        return "Error: explanation backend is not installed; recommendations above stand."
    if not EXPLAIN_API_KEY:
        return "Error: explanation backend is not configured (set API_KEY in your .env file)."

    try:
        model = _text_backend.GenerativeModel('gemini-2.5-flash')
        for attempt in range(max_retries):
            try:
                return model.generate_content(prompt).text
            except Exception as e:
                st.warning(f"Explanation service call failed (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(initial_delay * (2 ** attempt))
                else:
                    return f"Error: explanation service failed after {max_retries} attempts."
    except Exception as e:
        return f"An unexpected error occurred while preparing the explanation: {e}"
    return "Error: Max retries reached."


def predict_with_intervals(res, user_input):
    """Point predictions, calibrated interval bounds, and the success verdict."""
    meta = res["meta"]
    x = res["preprocessor"].transform(pd.DataFrame([user_input])[meta["input_features"]])
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype="float32")

    reg_scaled, proba = res["model"].predict(x, verbose=0)
    point = res["scaler"].inverse_transform(reg_scaled)[0]

    draws = np.stack([res["scaler"].inverse_transform(res["mc_model"].predict(x, verbose=0)[0])[0]
                      for _ in range(MC_PASSES)])
    sd = draws.std(axis=0)
    q = np.array([meta["conformal_q"][t] for t in meta["regression_targets"]])
    mean = draws.mean(axis=0)
    return point, mean - q * sd, mean + q * sd, bool(proba[0][0] > 0.5)


def window_verdict(low, high, lo, hi):
    """In-window call plus whether the calibrated interval makes it a confident one."""
    inside = lo >= low and hi <= high
    outside = hi < low or lo > high
    return ("in range" if inside else "out of range" if outside else "borderline"), (inside or outside)


# --- Load Resources ---
resources = load_resources(MODEL_DIR)
meta = resources["meta"]

if resources["errors"]:
    st.error("Issues during resource loading:")
    for err in resources["errors"]:
        st.warning(err)
    st.stop()

SUITABILITY_CRITERIA = {
    VALIDATED_USE_CASE: {
        t: {'ideal_range': tuple(meta["suitability_windows_train_split"][t]),
            'description': PROPERTY_NOTES[t]}
        for t in REGRESSION_TARGETS
    },
    **LITERATURE_CRITERIA,
}

# ==============================================================================
# --- UI Layout ---
# ==============================================================================
theme.page_header(
    "Gold Nanoparticle Synthesis Predictor",
    subtitle=(
        "Predict AuNP properties from the parameters you set before the reaction, with "
        "calibrated uncertainty, then receive deterministic optimization recommendations, "
        "each traceable to a synthesis method, the property out of range, and a one-line "
        "mechanistic justification."
    ),
    kicker="Predict & Optimize",
)

# --- Sidebar for Inputs ---
with st.sidebar:
    st.subheader("Synthesis parameters")
    st.caption("Only parameters you can set before the reaction. Morphology, aspect ratio, PDI "
               "and zeta potential are outcomes, so the model does not ask for them.")

    use_case = st.selectbox(
        "Select Use-Case",
        options=list(SUITABILITY_CRITERIA.keys()),
        help="The chosen use-case determines the ideal property ranges and tailors the analysis."
    )

    # The recommendations are always rule-based; this only adds a fuller written explanation.
    show_explanation = st.checkbox(
        "Show detailed explanation",
        value=True,
        help="Expands the recommendations into a fuller explanation with the underlying "
             "mechanism and practical lab guidance. The recommendations themselves are "
             "always rule-based and unchanged."
    )

    st.divider()

    user_input = {}
    for feature in meta["categorical_features"]:
        user_input[feature] = st.selectbox(
            label=feature.replace("_", " ").title(),
            options=[''] + meta["categorical_options"][feature], key=feature)
    for feature in meta["numeric_features"]:
        lo, hi, mid = meta["numeric_ranges"][feature]
        user_input[feature] = st.number_input(
            label=feature.replace("_", " ").title(),
            min_value=lo, max_value=hi, value=mid, key=feature)

# --- Main Panel for Results ---
theme.section_title("Analysis", caption=use_case)

with st.expander("View ideal property ranges for this use-case"):
    criteria_df = pd.DataFrame([
        {"Property": k.replace('_', ' ').title(), "Ideal Range": str(v['ideal_range']),
         "Description": v['description']}
        for k, v in SUITABILITY_CRITERIA[use_case].items()
    ])
    st.dataframe(criteria_df, use_container_width=True, hide_index=True)
    if use_case == VALIDATED_USE_CASE:
        st.caption("These ranges are **fitted to the training split** of this dataset "
                   "(5th-95th percentile of successful syntheses) and scored on held-out data.")
    else:
        st.caption("These ranges are **literature targets**. This dataset has no success label "
                   "for this use-case, so they are not validated here.")

# --- Prediction and Analysis ---
if st.button("Predict & analyze", type="primary", use_container_width=True):
    if any(val == '' or val is None for val in user_input.values()):
        st.warning("Please fill in all input fields in the sidebar.")
    else:
        with st.spinner("Running the model and generating recommendations..."):
            try:
                point, lo_arr, hi_arr, success = predict_with_intervals(resources, user_input)
                predictions = dict(zip(REGRESSION_TARGETS, point))
                lows = dict(zip(REGRESSION_TARGETS, lo_arr))
                highs = dict(zip(REGRESSION_TARGETS, hi_arr))

                theme.section_title(
                    "Predicted results",
                    caption=f"point prediction with a {int((1 - meta['alpha']) * 100)}% calibrated interval")

                with st.container(border=True):
                    res_col1, res_col2 = st.columns([1, 2])
                    with res_col1:
                        st.markdown('<div class="field-label">Predicted outcome</div>',
                                    unsafe_allow_html=True)
                        st.markdown(theme.status_pill(success), unsafe_allow_html=True)
                    with res_col2:
                        st.markdown('<div class="field-label">Predicted physical properties</div>',
                                    unsafe_allow_html=True)
                        prop_cols = st.columns(3)
                        for i, target in enumerate(REGRESSION_TARGETS):
                            prop_cols[i % 3].metric(
                                label=target.replace('_', ' ').title(),
                                value=f"{predictions[target]:.2f}",
                                delta=f"{lows[target]:.1f} to {highs[target]:.1f}",
                                delta_color="off")

                # Which in-window calls the interval actually supports.
                rows, uncertain = [], []
                for target, crit in SUITABILITY_CRITERIA[use_case].items():
                    low, high = crit['ideal_range']
                    verdict, confident = window_verdict(low, high, lows[target], highs[target])
                    if not confident:
                        uncertain.append(target.replace('_', ' ').title())
                    rows.append({
                        "Property": target.replace('_', ' ').title(),
                        "Predicted": f"{predictions[target]:.2f}",
                        "Interval": f"{lows[target]:.1f} to {highs[target]:.1f}",
                        "Window": f"{low} to {high}",
                        "Verdict": verdict,
                    })
                with st.container(border=True):
                    st.markdown('<div class="field-label">Against the window for this use-case</div>',
                                unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    if uncertain:
                        st.warning(
                            "The interval straddles a window boundary for "
                            f"{', '.join(uncertain)}, so that call is too close to make. "
                            "On held-out data this framework's in-window decisions are right 94 "
                            "to 99% of the time when the interval clears the boundary and 61 to "
                            "90% of the time when it does not.")
                    st.caption(
                        "Intervals come from Monte Carlo dropout with split-conformal "
                        "calibration. They reach their nominal coverage on average; the "
                        "predicted spread tracks the size of a given error only weakly, so read "
                        "them as a flag on borderline calls rather than a per-record error bar. "
                        "Borderline is common by design: on held-out data it covers 36 to 76% of "
                        "calls depending on the property, most often for drug loading and "
                        "targeting, whose intervals are widest.")

                st.divider()

                # Deterministic recommendations: every one is a pre-approved
                # (method, property, direction) lookup with a traceable justification.
                theme.section_title("Optimization recommendations", caption="rule-based")

                report = recommender.build_recommendation_report(
                    user_input=user_input,
                    predictions=predictions,
                    criteria=SUITABILITY_CRITERIA[use_case],
                    use_case=use_case,
                    max_items=3,
                    success_prediction=success,  # reconcile with the model's verdict
                )

                with st.container(border=True):
                    st.markdown(report["markdown"])
                    if report["unmatched"]:
                        st.info(
                            "Some deviations had no pre-validated rule for this synthesis "
                            "method and were flagged for chemist review rather than answered "
                            "with a guess.")

                # Optional detailed explanation: expands the approved recommendations with
                # deeper mechanism and practical lab guidance. Grounded in the rule table;
                # never changes the chemistry.
                if show_explanation and report["applied"]:
                    theme.section_title("Detailed explanation")
                    with st.container(border=True):
                        if not _TEXT_BACKEND_AVAILABLE or not EXPLAIN_API_KEY:
                            st.caption("Detailed explanation isn't configured on this machine. "
                                       "The recommendations above are complete on their own.")
                        else:
                            with st.spinner("Preparing a detailed explanation..."):
                                explanation = recommender.generate_explanation(report, generate_text)
                            if "Error:" not in explanation:
                                st.markdown(explanation)
                            else:
                                st.caption("Detailed explanation is unavailable right now; "
                                           "the recommendations above stand.")

            except Exception as e:
                st.error("An error occurred during prediction or analysis:")
                st.exception(e)

st.divider()
st.caption(
    f"Predictions come from the controllable-input model trained on {meta['dataset']} "
    f"(held-out R2: size {meta['test_r2']['Particle_Size_nm']}, "
    f"cytotoxicity {meta['test_r2']['Cytotoxicity']}, "
    f"drug loading {meta['test_r2']['Drug_Loading_Efficiency']}); optimization "
    "recommendations come from a deterministic rule table. Both are measured inside a "
    "simulated dataset and are not validated against wet-lab syntheses."
)
