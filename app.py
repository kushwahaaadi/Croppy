"""Streamlit interface for the crop recommendation prototype with animated video background and glassmorphism UI.

Run from the project root:  streamlit run app.py
"""
import base64
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_validation import FEATURE_LABELS, FEATURES, INPUT_RANGES, validate_inputs  # noqa: E402
from prediction import (  # noqa: E402
    ModelLoadError,
    ModelNotFoundError,
    load_metadata,
    load_model,
    out_of_training_range,
    predict_row,
)

MODELS_DIR = ROOT / "models"
VIDEO_PATH = ROOT / "assets" / "background.mp4"

st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_base64_video(file_path: Path) -> str:
    """Encode background video as base64."""
    if not file_path.is_file():
        return ""
    with open(file_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()


video_b64 = get_base64_video(VIDEO_PATH)

# 1. Custom CSS for background transparency, layout and glassmorphism styling
st.markdown(
    """
    <style>
    /* Ensure ALL Streamlit background layers are completely transparent */
    html, body, [data-testid="stApp"], .stApp, 
    [data-testid="stAppViewContainer"], section.main, 
    [data-testid="stMainBlockContainer"], [data-testid="stHeader"], 
    [data-testid="stBottom"], [data-testid="stVerticalBlock"] {
        background-color: transparent !important;
        background: transparent !important;
    }

    /* Fixed Fullscreen Background Video */
    #bg-video {
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        min-width: 100vw;
        min-height: 100vh;
        object-fit: cover;
        z-index: -2;
        pointer-events: none;
    }

    /* Ambient Dark Overlay to Guarantee High Contrast */
    .video-overlay {
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        z-index: -1;
        background: radial-gradient(circle at 50% 35%, rgba(10, 15, 30, 0.55) 0%, rgba(5, 10, 20, 0.85) 100%);
        pointer-events: none;
    }

    /* Sidebar Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(10, 15, 30, 0.78) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.12) !important;
    }
    [data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
    }

    /* Typography Defaults */
    h1, h2, h3, h4, h5, h6, p, span, label, div {
        color: #f8fafc;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.5px;
        text-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
        margin-bottom: 0.3rem;
    }
    .hero-title span {
        background: linear-gradient(120deg, #86efac, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #cbd5e1;
        max-width: 850px;
        margin-bottom: 1.8rem;
        line-height: 1.5;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.5);
    }

    /* Glassmorphism Cards & Form */
    .glass-panel {
        background: rgba(15, 23, 42, 0.68);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 18px;
        padding: 1.6rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
    }

    [data-testid="stForm"] {
        background: rgba(15, 23, 42, 0.68) !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 18px !important;
        padding: 1.8rem !important;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4) !important;
    }

    /* Buttons & Presets */
    .stButton > button {
        background: rgba(255, 255, 255, 0.08) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(10px) !important;
        font-weight: 600 !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
    }
    .stButton > button:hover {
        background: rgba(34, 197, 94, 0.3) !important;
        border-color: #4ade80 !important;
        color: #ffffff !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(34, 197, 94, 0.35) !important;
    }

    /* Submit Button */
    [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(135deg, #16a34a 0%, #15803d 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(134, 239, 172, 0.4) !important;
        border-radius: 14px !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        padding: 0.75rem 1.5rem !important;
        box-shadow: 0 8px 30px rgba(22, 163, 74, 0.45) !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    [data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 35px rgba(34, 197, 94, 0.6) !important;
    }

    /* Input Field Styling */
    div[data-baseweb="input"] {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        transition: border 0.2s ease !important;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #4ade80 !important;
        box-shadow: 0 0 0 1px #4ade80 !important;
    }
    div[data-baseweb="input"] input {
        color: #ffffff !important;
        font-weight: 500 !important;
    }

    /* Recommendation Result Card */
    .result-card {
        background: linear-gradient(135deg, rgba(22, 101, 52, 0.55) 0%, rgba(15, 23, 42, 0.85) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(74, 222, 128, 0.45);
        border-radius: 20px;
        padding: 1.8rem;
        margin: 1.5rem 0;
        box-shadow: 0 16px 45px rgba(0, 0, 0, 0.5);
    }
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .crop-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #f0fdf4 !important;
        text-shadow: 0 2px 12px rgba(0, 0, 0, 0.6);
        margin: 0;
    }
    .confidence-badge {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: #ffffff !important;
        padding: 0.4rem 1.1rem;
        border-radius: 9999px;
        font-size: 0.95rem;
        font-weight: 700;
        box-shadow: 0 4px 18px rgba(16, 185, 129, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    .result-description {
        margin-top: 0.8rem;
        color: #e2e8f0;
        font-size: 1.05rem;
        line-height: 1.6;
    }

    /* pH Badge */
    .ph-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.35rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }

    /* Progress bar adjustments */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #3b82f6 0%, #10b981 100%) !important;
        border-radius: 9999px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 2. Inject Background Video Tag
st.markdown(
    f"""
    <video autoplay loop muted playsinline id="bg-video">
        <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
    </video>
    <div class="video-overlay"></div>
    """,
    unsafe_allow_html=True,
)

# Header Section
st.markdown('<div class="hero-title">🌾 Crop <span>Recommendation</span> System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">High-precision agro-climatic decision engine powered by Statistical Machine Learning. '
    'Analyze nitrogen, phosphorus, potassium, and microclimate indices to forecast ideal crop viability.</div>',
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model(MODELS_DIR)


@st.cache_data
def get_metadata():
    return load_metadata(MODELS_DIR)


try:
    pipeline = get_model()
except (ModelNotFoundError, ModelLoadError) as exc:
    st.error(str(exc))
    st.stop()

metadata = get_metadata()
features = metadata.get("features", FEATURES)

# Sidebar with model metadata and information
with st.sidebar:
    st.markdown("### 📊 Model Architecture")
    if metadata:
        st.markdown(f"**Model:** `{metadata.get('selected_model', 'Random Forest')}`")
        if "test_accuracy" in metadata:
            st.metric("Test Accuracy", f"{metadata['test_accuracy'] * 100:.2f}%")
            st.metric("Test Macro-F1", f"{metadata['test_macro_f1']:.3f}")
        st.write(f"**Supported Crops:** {len(metadata.get('classes', []))} varieties")
        st.caption(
            "Evaluation performed via 5-fold Stratified Cross-Validation on held-out test splits."
        )
    else:
        st.info("Training metadata not found; showing inference pipeline only.")

    st.markdown("---")
    st.markdown("### 🧭 Quick Guide")
    st.markdown(
        """
        - **⚡ Presets:** Tap any preset button to auto-fill representative soil/climate data.
        - **🧪 Soil:** Adjust Nitrogen (N), Phosphorus (P), Potassium (K), and pH.
        - **🌦️ Climate:** Set Temperature, Relative Humidity, and Rainfall.
        - **🌱 Predict:** Click the button to inspect top recommendations and confidence scores.
        """
    )

# -----------------------------------------------------------------------------
# 1. ONE-CLICK DEMO PRESETS
# -----------------------------------------------------------------------------
PRESETS = {
    "🌾 Rice": {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "ph": 6.5,
        "temperature": 23.6,
        "humidity": 82.3,
        "rainfall": 236.0,
    },
    "☕ Coffee": {
        "N": 101.0,
        "P": 28.0,
        "K": 30.0,
        "ph": 6.8,
        "temperature": 25.5,
        "humidity": 58.9,
        "rainfall": 158.0,
    },
    "🪴 Cotton": {
        "N": 118.0,
        "P": 46.0,
        "K": 19.0,
        "ph": 6.9,
        "temperature": 24.0,
        "humidity": 80.0,
        "rainfall": 80.0,
    },
    "🍎 Apple": {
        "N": 21.0,
        "P": 134.0,
        "K": 199.0,
        "ph": 5.9,
        "temperature": 22.5,
        "humidity": 92.3,
        "rainfall": 110.0,
    },
    "🌽 Maize": {
        "N": 78.0,
        "P": 48.0,
        "K": 20.0,
        "ph": 6.2,
        "temperature": 22.4,
        "humidity": 65.0,
        "rainfall": 85.0,
    },
}

# Initialize session state with default values if not already present
if "in_N" not in st.session_state:
    for k, v in PRESETS["🌾 Rice"].items():
        st.session_state[f"in_{k}"] = v

st.markdown("### ⚡ Quick Presets")
preset_cols = st.columns(len(PRESETS))
for col, (preset_name, preset_vals) in zip(preset_cols, PRESETS.items()):
    if col.button(preset_name, use_container_width=True):
        for k, v in preset_vals.items():
            st.session_state[f"in_{k}"] = v
        st.rerun()

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. LOGICALLY GROUPED INPUTS (SOIL vs. CLIMATE) & NUMBER CONTROLS
# -----------------------------------------------------------------------------
def get_ph_badge(ph_val: float) -> str:
    """Return color-coded HTML badge for soil pH scale."""
    if ph_val < 5.5:
        return '<span class="ph-badge" style="background: rgba(239, 68, 68, 0.25); color: #fca5a5; border: 1px solid #ef4444;">🔴 Strongly Acidic (&lt; 5.5)</span>'
    elif ph_val < 6.5:
        return '<span class="ph-badge" style="background: rgba(245, 158, 11, 0.25); color: #fde68a; border: 1px solid #f59e0b;">🟡 Moderately Acidic (5.5 - 6.5)</span>'
    elif ph_val <= 7.5:
        return '<span class="ph-badge" style="background: rgba(34, 197, 94, 0.25); color: #86efac; border: 1px solid #22c55e;">🟢 Neutral / Optimal (6.5 - 7.5)</span>'
    elif ph_val <= 8.5:
        return '<span class="ph-badge" style="background: rgba(59, 130, 246, 0.25); color: #93c5fd; border: 1px solid #3b82f6;">🟡 Moderately Alkaline (7.5 - 8.5)</span>'
    else:
        return '<span class="ph-badge" style="background: rgba(168, 85, 247, 0.25); color: #d8b4fe; border: 1px solid #a855f7;">🔵 Strongly Alkaline (&gt; 8.5)</span>'


with st.form("prediction_form"):
    st.markdown("### 📝 Parameter Calibration")
    col_soil, col_climate = st.columns(2)

    with col_soil:
        st.markdown("#### 🧪 Soil Mineral Matrix")
        raw_N = st.number_input(
            "Nitrogen (N) [Ratio in soil]",
            min_value=float(INPUT_RANGES["N"][0]),
            max_value=float(INPUT_RANGES["N"][1]),
            step=1.0,
            help="Accepted range: 0 to 300",
            key="in_N",
        )
        raw_P = st.number_input(
            "Phosphorus (P) [Ratio in soil]",
            min_value=float(INPUT_RANGES["P"][0]),
            max_value=float(INPUT_RANGES["P"][1]),
            step=1.0,
            help="Accepted range: 0 to 300",
            key="in_P",
        )
        raw_K = st.number_input(
            "Potassium (K) [Ratio in soil]",
            min_value=float(INPUT_RANGES["K"][0]),
            max_value=float(INPUT_RANGES["K"][1]),
            step=1.0,
            help="Accepted range: 0 to 400",
            key="in_K",
        )
        raw_ph = st.number_input(
            "Soil Acidity (pH Level)",
            min_value=float(INPUT_RANGES["ph"][0]),
            max_value=float(INPUT_RANGES["ph"][1]),
            step=0.1,
            format="%.2f",
            help="Accepted range: 0.0 to 14.0",
            key="in_ph",
        )
        st.markdown(get_ph_badge(raw_ph), unsafe_allow_html=True)

    with col_climate:
        st.markdown("#### 🌦️ Microclimate Conditions")
        raw_temp = st.number_input(
            "Ambient Temperature (°C)",
            min_value=float(INPUT_RANGES["temperature"][0]),
            max_value=float(INPUT_RANGES["temperature"][1]),
            step=0.5,
            format="%.1f",
            help="Accepted range: -10°C to 60°C",
            key="in_temperature",
        )
        raw_humidity = st.number_input(
            "Relative Humidity (%)",
            min_value=float(INPUT_RANGES["humidity"][0]),
            max_value=float(INPUT_RANGES["humidity"][1]),
            step=0.5,
            format="%.1f",
            help="Accepted range: 0% to 100%",
            key="in_humidity",
        )
        raw_rainfall = st.number_input(
            "Annual Precipitation / Rainfall (mm)",
            min_value=float(INPUT_RANGES["rainfall"][0]),
            max_value=float(INPUT_RANGES["rainfall"][1]),
            step=1.0,
            format="%.1f",
            help="Accepted range: 0 to 1000 mm",
            key="in_rainfall",
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🌱 Compute Optimal Crop Recommendation", use_container_width=True)

# -----------------------------------------------------------------------------
# 3. PREDICTION RESULT CARD & TOP PROBABILITIES
# -----------------------------------------------------------------------------
CROP_ICONS = {
    "apple": "🍎",
    "banana": "🍌",
    "blackgram": "🌱",
    "chickpea": "🧆",
    "coconut": "🥥",
    "coffee": "☕",
    "cotton": "🪴",
    "grapes": "🍇",
    "jute": "🌿",
    "kidneybeans": "🫘",
    "lentil": "🍲",
    "maize": "🌽",
    "mango": "🥭",
    "mothbeans": "🌾",
    "mungbean": "🌱",
    "muskmelon": "🍈",
    "orange": "🍊",
    "papaya": "🍈",
    "pigeonpeas": "🌿",
    "pomegranate": "🍎",
    "rice": "🌾",
    "watermelon": "🍉",
}

if submitted:
    raw_inputs = {
        "N": raw_N,
        "P": raw_P,
        "K": raw_K,
        "temperature": raw_temp,
        "humidity": raw_humidity,
        "ph": raw_ph,
        "rainfall": raw_rainfall,
    }
    values, errors = validate_inputs(raw_inputs)
    if errors:
        for message in errors:
            st.error(message)
    else:
        label, probabilities = predict_row(pipeline, values, features)

        for message in out_of_training_range(values, metadata):
            st.warning(message)

        crop_name = label.capitalize()
        icon = CROP_ICONS.get(label.lower(), "🌱")

        top_confidence = (
            f"{probabilities.iloc[0] * 100:.1f}% Match" if probabilities is not None else "Recommended"
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-header">
                    <h2 class="crop-title">{icon} Recommended Crop: {crop_name}</h2>
                    <span class="confidence-badge">✨ {top_confidence}</span>
                </div>
                <div class="result-description">
                    The statistical classifier identifies <strong>{crop_name}</strong> as possessing the optimal agronomic fit
                    for your specified soil mineral profile (N: {raw_N:g}, P: {raw_P:g}, K: {raw_K:g}, pH: {raw_ph:g}) 
                    and climate environment ({raw_temp:g}°C, {raw_humidity:g}% humidity, {raw_rainfall:g}mm precipitation).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Styled Probability Breakdown
        if probabilities is not None:
            st.markdown(
                """
                <div class="glass-panel">
                    <h3 style="margin-top: 0; margin-bottom: 1.2rem;">📊 Top Candidate Suitability Distribution</h3>
                """,
                unsafe_allow_html=True,
            )
            top_5 = probabilities.head(5)

            for crop, prob in top_5.items():
                crop_label = str(crop).capitalize()
                c_icon = CROP_ICONS.get(str(crop).lower(), "🌱")
                col_name, col_bar, col_pct = st.columns([2, 5, 1])

                with col_name:
                    st.write(f"{c_icon} **{crop_label}**")
                with col_bar:
                    st.progress(float(prob))
                with col_pct:
                    st.write(f"**{prob * 100:.1f}%**")

            st.caption(
                "Estimated class probabilities reflect model pattern confidence over the benchmark training distribution."
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.info(
            "💡 **Agronomic Advisory:** Model predictions serve as analytical guidance. Always cross-reference with "
            "localized soil test reports, regional crop calendars, and local agricultural extension officers."
        )
