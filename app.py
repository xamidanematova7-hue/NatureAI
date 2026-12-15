

from pathlib import Path

import textwrap
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# =========================
# CONFIG
# =========================

st.set_page_config(
    page_title="NatureAI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = Path("models/bird_forest_model.keras")
CLASSES = ["Bird", "Forest"]

TEST_ACCURACY = 100.0


# =========================
# LOAD MODEL
# =========================

def show_html(content):
    st.markdown(
        textwrap.dedent(content).strip(),
        unsafe_allow_html=True
    )

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("AI modeli topilmadi!")
    st.stop()

model = load_model()


# =========================
# SESSION STATE
# =========================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# =========================
# DESIGN
# =========================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        linear-gradient(
            rgba(3, 17, 13, .78),
            rgba(3, 17, 13, .90)
        ),
        url("https://images.unsplash.com/photo-1448375240586-882707db888b?w=2000&q=90");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;

    font-family: 'Inter', sans-serif;
    color: white;
}

header, footer, #MainMenu {
    visibility: hidden;
}

[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    max-width: 900px;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

.hero {
    text-align: center;
    padding: 45px 10px 30px;
    animation: appear 1s ease;
}

.logo {
    font-size: 55px;
    filter: drop-shadow(0 0 20px #a3e635);
}

.hero h1 {
    font-size: clamp(42px, 7vw, 72px);
    font-weight: 800;
    letter-spacing: -3px;
    margin: 12px 0;
    color: #f3fce9;
    text-shadow: 0 5px 30px rgba(0,0,0,.5);
}

.hero h1 span {
    color: #b5ed65;
}

.hero p {
    color: #c0d1c5;
    font-size: 15px;
    letter-spacing: 1px;
}

.upload-card {
    background: rgba(13, 35, 26, .72);
    backdrop-filter: blur(25px);
    -webkit-backdrop-filter: blur(25px);
    border: 1px solid rgba(190, 235, 165, .25);
    border-radius: 25px;
    padding: 30px;
    box-shadow:
        0 25px 70px rgba(0,0,0,.4),
        inset 0 1px 1px rgba(255,255,255,.12);
}

.upload-title {
    font-size: 21px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 8px;
    color: #e8f6df;
}

.upload-sub {
    color: #a9c0ad;
    text-align: center;
    font-size: 13px;
    margin-bottom: 25px;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.045);
    border: 1px dashed rgba(190,235,165,.55);
    border-radius: 18px;
    padding: 20px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small {
    color: #e3f1e5 !important;
}

[data-testid="stFileUploader"] button {
    background: #b5ed65 !important;
    color: #102317 !important;
    border: none !important;
    border-radius: 10px !important;
}

.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 14px;
    border: 1px solid #d2ff9c;
    background: linear-gradient(135deg, #b5ed65, #72a832);
    color: #102317;
    font-size: 16px;
    font-weight: 800;
    box-shadow: 0 8px 30px rgba(145,210,75,.25);
    transition: all .3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 35px rgba(145,210,75,.4);
    background: linear-gradient(135deg, #d5ff9e, #9bd84b);
    color: #102317;
    border: 1px solid white;
}

[data-testid="stImage"] img {
    border-radius: 18px;
    border: 1px solid rgba(190,235,165,.3);
    box-shadow: 0 15px 40px rgba(0,0,0,.35);
}

.result-card {
    margin-top: 25px;
    padding: 28px;
    text-align: center;
    background: rgba(17, 55, 35, .82);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(181,237,101,.4);
    border-radius: 22px;
    box-shadow: 0 20px 55px rgba(0,0,0,.35);
    animation: appear .7s ease;
}

.result-icon {
    font-size: 55px;
    filter: drop-shadow(0 0 15px rgba(181,237,101,.4));
}

.result-label {
    color: #b5ed65;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
    margin-top: 15px;
}

.result-name {
    font-size: 40px;
    font-weight: 800;
    margin: 8px 0;
    color: white;
}

.result-percent {
    color: #c5f58b;
    font-size: 35px;
    font-weight: 800;
}

.analysis-title {
    color: #c5edaa;
    font-size: 17px;
    font-weight: 700;
    margin-top: 30px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: rgba(13, 35, 26, .78);
    border: 1px solid rgba(190,235,165,.2);
    padding: 17px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #dcebe0;
}

div[data-testid="stMetricValue"] {
    color: #c5f58b;
    font-weight: 800;
}

div[data-testid="stProgressBar"] > div {
    background: rgba(255,255,255,.13);
    border-radius: 20px;
    height: 12px;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #6caa36, #d0ff91);
    border-radius: 20px;
}

.accuracy-card {
    margin-top: 25px;
    padding: 23px;
    text-align: center;
    background: rgba(163,230,53,.09);
    border: 1px solid rgba(163,230,53,.3);
    border-radius: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,.2);
}

.accuracy-title {
    color: #b5ed65;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.accuracy-number {
    color: #d2ff9c;
    font-size: 39px;
    font-weight: 800;
    margin: 10px 0;
}

.accuracy-description {
    color: #a9c0ad;
    font-size: 12px;
}

.note {
    color: #9bb3a0;
    text-align: center;
    font-size: 11px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #91a997;
    font-size: 11px;
    margin-top: 35px;
    letter-spacing: 1px;
}

@keyframes appear {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

</style>
""", unsafe_allow_html=True)


# =========================
# HEADER
# =========================

st.markdown("""
<div class="hero">
    <div class="logo">🌿</div>
    <h1>Nature<span>AI</span></h1>
    <p>ARTIFICIAL INTELLIGENCE · IMAGE RECOGNITION</p>
</div>
""", unsafe_allow_html=True)


# =========================
# UPLOAD PANEL
# =========================

show_html("""
    <div class="upload-card">
        <div class="upload-title">
            Rasmingizni yuklang
        </div>
        <div class="upload-sub">
            Sun'iy intellekt rasmda qush yoki o‘rmon
            borligini aniqlaydi.
        </div>
    </div>
""")

uploaded = st.file_uploader(
    "Rasm tanlang",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="visible"
)

# =========================
# IMAGE PREVIEW
# =========================

if uploaded:

    image = Image.open(uploaded).convert("RGB")

    st.markdown("<br>", unsafe_allow_html=True)

    st.image(
        image,
        caption="Yuklangan rasm",
        use_container_width=True
    )

    if st.button(
        "✦  RASMINI ANIQLASH",
        use_container_width=True
    ):

        with st.spinner("AI rasmingizni tahlil qilmoqda..."):

            resized = image.resize((224, 224))

            array = np.array(
                resized,
                dtype=np.float32
            )

            prediction = model.predict(
                np.expand_dims(array, axis=0),
                verbose=0
            )[0]

            bird_score = float(prediction[0]) * 100
            forest_score = float(prediction[1]) * 100

            index = int(np.argmax(prediction))

            result = CLASSES[index]

            confidence = float(prediction[index]) * 100

            st.session_state.prediction_result = {
                "result": result,
                "confidence": confidence,
                "bird": bird_score,
                "forest": forest_score
            }



# =========================
# RESULT
# =========================

if st.session_state.prediction_result is not None:

    data = st.session_state.prediction_result

    result = data["result"]
    confidence = data["confidence"]
    bird_score = data["bird"]
    forest_score = data["forest"]

    emoji = "🐦" if result == "Bird" else "🌳"

    st.markdown("---")

    # Main result
    with st.container(border=True):

        st.markdown(
            f"<h1 style='text-align:center'>{emoji}</h1>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<h4 style='text-align:center;color:#b5ed65'>"
            "AI PREDICTION RESULT</h4>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<h1 style='text-align:center'>{result}</h1>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<h1 style='text-align:center;color:#b5ed65'>"
            f"{confidence:.2f}%</h1>",
            unsafe_allow_html=True
        )

        st.caption("Modelning ushbu rasm uchun ishonch bahosi")

    # Prediction analysis
    st.markdown("### 📊 AI Prediction Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("🐦 Bird", f"{bird_score:.2f}%")
        st.progress(bird_score / 100)

    with col2:
        st.metric("🌳 Forest", f"{forest_score:.2f}%")
        st.progress(forest_score / 100)

    # Model accuracy
    st.markdown("---")
    st.markdown("### 🎯 Model Test Accuracy")

    with st.container(border=True):

        st.metric(
            label="Test Accuracy",
            value="100%"
        )

        st.progress(1.0)

        st.caption(
            "60 ta test rasmi bo‘yicha model aniqligi."
        )

    st.caption(
        "Eslatma: rasmning ishonch bahosi va test aniqligi "
        "ikki xil ko‘rsatkich hisoblanadi."
    )

# =========================
# FOOTER
# =========================

st.markdown("""
<div class="footer">
    🌿 NATUREAI · POWERED BY TENSORFLOW
</div>
""", unsafe_allow_html=True)
