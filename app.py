"""Streamlit deployment app.

Run locally:   streamlit run app.py
Upload an eye or mouth image -> predicted class + fatigue level + advice.
"""
import streamlit as st
from PIL import Image

from src.config import CLASS_NAMES, MODELS_DIR
from src.predict import load_model, predict_image

st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="🚗")
st.title("🚗 Driver Drowsiness Detection")
st.write("Upload a driver **eye** or **mouth** image. The model predicts one of "
         "Closed / Open / no_yawn / yawn and converts it into a fatigue level: "
         "**0 Alert, 1 Mild Fatigue, 2 Severe Fatigue**.")

available = [p.name for p in sorted(MODELS_DIR.glob("*.keras"))]
if not available:
    st.error("No trained model found in models/. Train first: `python -m src.train`")
    st.stop()

choice = st.selectbox("Choose model", available,
                      index=available.index("mobilenetv2.keras")
                      if "mobilenetv2.keras" in available else 0)


@st.cache_resource
def get_model(name):
    model, _ = load_model(MODELS_DIR / name)
    return model


uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", width=320)
    result = predict_image(get_model(choice), image)
    level = result["level"]
    colour = {0: "🟢", 1: "🟠", 2: "🔴"}[level]
    st.subheader(f"{colour} Fatigue Level {level}: {result['label']}")
    st.write(f"**Predicted class:** {result['predicted_class']} "
             f"({result['confidence']:.1%} confidence)")
    st.write(result["advice"])
    st.bar_chart({c: result["probabilities"][c] for c in CLASS_NAMES})
