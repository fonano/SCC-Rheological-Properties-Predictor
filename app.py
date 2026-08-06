"""
SCC Rheological Properties Predictor
====================================
Predicts the viscosity and yield stress of self-compacting concrete from
three standard fresh-state tests, using two CatBoost models optimised with
a genetic algorithm.

Acceptance criterion: the SCC area of Wallevik (2011). A mixture is accepted
when its predicted state falls inside the polygon or touches its boundary.

Assets expected in ./assets/
    page_icon.png      browser tab icon
    bg_concrete.png    page background
    icon_slump.png     slump-flow illustration
    icon_vfunnel.png   V-funnel illustration
    icon_lbox.png      L-box illustration

Run locally:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py
"""

import base64
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from catboost import CatBoostRegressor
from matplotlib.path import Path

# ============================================================
# CONFIGURATION
# ============================================================

APP_VERSION = "1.1"

ASSETS = "assets"
ICON_PATH = os.path.join(ASSETS, "page_icon.png")
BG_PATH = os.path.join(ASSETS, "bg_concrete.png")

# Span of the training database. Beyond these values the boosted trees
# stop responding to the input, so the user is warned.
CAL = {"slump": (52.0, 88.0), "vfunnel": (3.0, 60.0), "lbox": (0.29, 1.01)}

st.set_page_config(
    page_title="SCC Rheological Properties Predictor",
    page_icon=ICON_PATH if os.path.exists(ICON_PATH) else "🧱",
    layout="centered",
)

# ============================================================
# BACKGROUND AND STYLING
# ============================================================


def _b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def set_background(image_path):
    if not os.path.exists(image_path):
        return
    encoded = _b64(image_path)
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(10, 12, 15, 0.55), rgba(10, 12, 15, 0.65)),
                               url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        h1, h2, h3, p, label, .stMarkdown, .stCaption {{
            color: #f2f2f2 !important;
        }}

        .test-card {{
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 14px;
            padding: 14px 14px 4px 14px;
            margin-bottom: 10px;
            backdrop-filter: blur(3px);
        }}

        .test-card img {{
            border-radius: 10px;
            object-fit: cover;
            width: 100%;
            height: 150px;
            display: block;
        }}

        .test-title {{
            font-weight: 600;
            font-size: 0.95rem;
            margin-top: 8px;
            margin-bottom: 2px;
            text-align: center;
        }}

        .test-range {{
            font-size: 0.78rem;
            opacity: 0.75;
            text-align: center;
            margin-bottom: 4px;
        }}

        div[data-testid="stMetric"] {{
            background: rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 12px;
            border: 1px solid rgba(255, 255, 255, 0.15);
        }}

        div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"] {{
            color: #f2f2f2 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


set_background(BG_PATH)


def image_card(image_path, title, calibration=""):
    """One self-contained card: image, title, calibration range."""
    if not os.path.exists(image_path):
        st.warning(f"Image not found: {image_path}")
        return
    st.markdown(
        f"""
        <div class="test-card">
            <img src="data:image/png;base64,{_b64(image_path)}" />
            <div class="test-title">{title}</div>
            <div class="test-range">{calibration}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# RHEOLOGICAL ACCEPTANCE AREA  --  Wallevik (2011)
# Vertices in (plastic viscosity mu [Pa.s], yield stress tau0 [Pa]).
# ============================================================

SCC_AREA_VERTICES = [
    (15, 35),    # lower-left corner
    (15, 64),    # upper-left corner
    (70, 20),    # upper boundary bends here
    (117, 0),    # upper boundary meets the baseline
    (49, 0),     # lower boundary, left end
    (15, 35),    # closes the polygon
]
_scc_area_path = Path(SCC_AREA_VERTICES)


def _point_segment_distance(px, py, ax_, ay, bx, by):
    dx, dy = bx - ax_, by - ay
    if dx == dy == 0:
        return ((px - ax_) ** 2 + (py - ay) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - ax_) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    cx, cy = ax_ + t * dx, ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def distance_to_boundary(mu, tau0):
    v = SCC_AREA_VERTICES
    return min(_point_segment_distance(mu, tau0, *v[i], *v[i + 1])
               for i in range(len(v) - 1))


def is_rheology_acceptable(mu, tau0, tolerance=2.0):
    """Inside the SCC area, or touching its boundary within the tolerance."""
    if _scc_area_path.contains_point((mu, tau0)):
        return True
    return distance_to_boundary(mu, tau0) <= tolerance


def plot_acceptance_chart(mu, tau0):
    accepted = is_rheology_acceptable(mu, tau0)
    colour = "#2ecc71" if accepted else "#e74c3c"

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    px = [v[0] for v in SCC_AREA_VERTICES]
    py = [v[1] for v in SCC_AREA_VERTICES]
    ax.fill(px, py, color="#2ecc71", alpha=0.12)
    ax.plot(px, py, color="#f2f2f2", linewidth=1.5,
            label="SCC Area (Wallevik, 2011)")

    ax.scatter([mu], [tau0], color=colour, s=140, zorder=5,
               edgecolor="white", linewidth=1.2, label="Predicted mix")
    ax.annotate(f"({mu:.1f}, {tau0:.1f})", (mu, tau0),
                textcoords="offset points", xytext=(12, 10),
                fontsize=9, color=colour, weight="bold")

    ax.set_xlabel("Plastic viscosity μ (Pa·s)", color="#f2f2f2")
    ax.set_ylabel("Yield stress τ₀ (Pa)", color="#f2f2f2")
    # The frame follows the point when it lies far outside, so a rejected
    # mixture is never drawn off-canvas.
    ax.set_xlim(0, max(150.0, mu * 1.20))
    ax.set_ylim(0, max(70.0, tau0 * 1.20))
    ax.tick_params(colors="#f2f2f2")
    for spine in ax.spines.values():
        spine.set_color("#f2f2f2")
    ax.grid(True, alpha=0.15, color="#f2f2f2")

    legend = ax.legend(loc="upper right", fontsize=8,
                       facecolor="#1a1c1f", edgecolor="#f2f2f2")
    for t in legend.get_texts():
        t.set_color("#f2f2f2")
    ax.set_title("Rheological acceptance check (±2 tolerance)", color="#f2f2f2")
    fig.tight_layout()
    return fig, accepted


def out_of_domain(slump, vfunnel, lbox):
    """Inputs lying outside the range covered by the training data."""
    flags = []
    for name, value, (lo, hi) in [
        ("Slump flow", slump, CAL["slump"]),
        ("V-funnel time", vfunnel, CAL["vfunnel"]),
        ("L-box ratio", lbox, CAL["lbox"]),
    ]:
        if value < lo or value > hi:
            flags.append(f"{name} = {value:g}, outside {lo:g} to {hi:g}")
    return flags


# ============================================================
# HEADER
# ============================================================

st.title("SCC Rheological Properties Predictor")
st.write(
    "Predict **Viscosity (Pa·s)** and **Yield stress (Pa)** of self-compacting "
    "concrete from 3 standard fresh-state tests, using CatBoost models "
    "optimized with a Genetic Algorithm."
)

# ============================================================
# LOAD MODELS
# ============================================================


@st.cache_resource
def load_models():
    visc = CatBoostRegressor()
    visc.load_model("viscosity_model.cbm")
    ys = CatBoostRegressor()
    ys.load_model("yield_stress_model.cbm")
    return visc, ys


try:
    viscosity_model, yield_stress_model = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(
        "Could not load model files. Make sure 'viscosity_model.cbm' and "
        "'yield_stress_model.cbm' are in the same folder as this app.py file."
    )
    st.caption(f"Technical detail: {e}")

# ============================================================
# INPUT FORM
# ============================================================

st.subheader("Fresh-state test inputs")

col1, col2, col3 = st.columns(3)

with col1:
    image_card(os.path.join(ASSETS, "icon_slump.png"), "Slump Flow (cm)",
               "calibrated 52 – 88 cm")
    slump_flow = st.number_input(
        "Slump flow (cm)", min_value=40.0, max_value=100.0, value=66.8, step=0.1,
        help="Typical range in the training data: 52 to 88 cm",
        label_visibility="collapsed")

with col2:
    image_card(os.path.join(ASSETS, "icon_vfunnel.png"), "V-Funnel (s)",
               "calibrated 3 – 60 s")
    v_funnel = st.number_input(
        "V-Funnel flow (s)", min_value=0.0, max_value=80.0, value=17.6, step=0.1,
        help="Typical range in the training data: 3 to 60 s",
        label_visibility="collapsed")

with col3:
    image_card(os.path.join(ASSETS, "icon_lbox.png"), "L-Box",
               "calibrated 0.29 – 1.01")
    l_box = st.number_input(
        "L-Box ratio", min_value=0.0, max_value=1.2, value=0.84, step=0.01,
        help="Typical range in the training data: 0.29 to 1.01",
        label_visibility="collapsed")

# ============================================================
# PREDICT
# ============================================================

if st.button("Predict", type="primary", use_container_width=True):
    if not models_loaded:
        st.warning("Models aren't loaded. Check the error above before predicting.")
    else:
        flags = out_of_domain(slump_flow, v_funnel, l_box)
        if flags:
            st.warning(
                "**Outside the range of the training data:** " + "; ".join(flags) +
                ". Gradient boosted trees do not extrapolate. Beyond the training "
                "data the prediction stops responding to the input and stays "
                "constant, with no visible sign that this has happened. Treat the "
                "results below as unreliable."
            )

        X_input = [[slump_flow, v_funnel, l_box]]
        try:
            pred_viscosity = float(viscosity_model.predict(X_input)[0])
            pred_yield_stress = float(yield_stress_model.predict(X_input)[0])
        except Exception as e:
            st.error("Prediction failed. Check that your model files match the "
                     "expected input format.")
            st.caption(f"Technical detail: {e}")
            st.stop()

        st.subheader("Predicted results")
        r1, r2 = st.columns(2)
        r1.metric("Viscosity", f"{pred_viscosity:.2f} Pa·s")
        r2.metric("Yield stress", f"{pred_yield_stress:.2f} Pa")

        st.subheader("Rheological acceptance")
        fig, accepted = plot_acceptance_chart(pred_viscosity, pred_yield_stress)

        if accepted:
            st.success(
                f"✅ Acceptable — τ₀ = {pred_yield_stress:.1f} Pa, "
                f"μ = {pred_viscosity:.1f} Pa·s falls inside the SCC Area "
                f"(Wallevik, 2011)."
            )
        else:
            d = distance_to_boundary(pred_viscosity, pred_yield_stress)
            st.error(
                f"⚠️ Outside the typical range — τ₀ = {pred_yield_stress:.1f} Pa, "
                f"μ = {pred_viscosity:.1f} Pa·s falls outside the SCC Area, "
                f"{d:.1f} units from its boundary. Check the mix dosage before "
                f"casting."
            )

        st.pyplot(fig, use_container_width=True)

st.divider()
st.caption(f"SCC Rheological Properties Predictor · version {APP_VERSION}")