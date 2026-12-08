import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

IMG_SIZE = 224
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_oscc_model.keras")

st.set_page_config(
    page_title="Oral Cancer (OSCC) Detection",
    page_icon="🩺",
    layout="centered",
)


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def predict_image(model, image: Image.Image):
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # Model output: 0 -> CANCER, 1 -> NON CANCER
    prediction = float(model.predict(img_array, verbose=0)[0][0])
    normal_prob = prediction * 100.0
    cancer_prob = (1.0 - prediction) * 100.0
    return prediction, cancer_prob, normal_prob


st.title("🩺 Oral Cancer (OSCC) Detection")
st.write("Capture an image using your webcam or upload a photo to run MobileNetV2 inference.")

with st.spinner("Loading model..."):
    model = get_model()

tab_camera, tab_upload = st.tabs(["📷 Webcam Capture", "📁 Upload Image"])

captured_image = None

with tab_camera:
    camera_file = st.camera_input("Take a photo using your browser webcam")
    if camera_file is not None:
        captured_image = Image.open(camera_file)

with tab_upload:
    uploaded_file = st.file_uploader("Upload an oral cavity image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        captured_image = Image.open(uploaded_file)

if captured_image is not None:
    st.divider()
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(captured_image, caption="Input Image", use_container_width=True)

    with col2:
        with st.spinner("Analyzing..."):
            prediction, cancer_prob, normal_prob = predict_image(model, captured_image)

        if prediction > 0.5:
            st.success("### NON CANCER")
        else:
            st.error("### CANCER DETECTED")

        st.metric("Cancer Probability", f"{cancer_prob:.2f}%")
        st.metric("Normal Probability", f"{normal_prob:.2f}%")

st.caption("⚠️ Disclaimer: This tool is for research and educational purposes only and is not a substitute for professional medical diagnosis.")
