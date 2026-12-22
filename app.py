"""Streamlit demo for traffic-sign image classification."""
import streamlit as st
from PIL import Image
from predict import SignPredictor

st.set_page_config(page_title="SignSight", page_icon="🚦", layout="centered")
st.title("🚦 SignSight")
st.caption("German Traffic Sign Recognition using a PyTorch CNN")

@st.cache_resource
def load_predictor():
    return SignPredictor()

try:
    predictor = load_predictor()
except (FileNotFoundError, RuntimeError) as error:
    st.error(f"Could not load the trained model: {error}")
    st.info("Train the model first with python main.py and ensure the checkpoint and classes.json exist.")
    st.stop()

uploaded_file = st.file_uploader("Upload a traffic-sign image", type=["png", "jpg", "jpeg", "webp"])
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    if st.button("Classify image", type="primary"):
        with st.spinner("Analyzing image..."):
            result = predictor.predict(image)
        st.success(f"Predicted class: {result['class_name']}")
        st.metric("Confidence", f"{result['confidence']:.1%}")
        st.progress(result["confidence"])
