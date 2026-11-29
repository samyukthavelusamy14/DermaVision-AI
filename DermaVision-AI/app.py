
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DermaVision AI",
    page_icon="✨",
    layout="wide"
)

st.title("✨ DermaVision AI")
st.subheader("Experimental AI Skin Image Analysis")

st.write(
    "Upload or capture a skin image to explore an "
    "experimental AI classification."
)

# App is inside DermaVision-AI, models folder is one level above.
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "skin_classifier.onnx"
CLASSES_PATH = PROJECT_DIR / "models" / "model_classes.json"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        classes = json.load(file)

    return session, classes


# --------------------------------------------------
# IMAGE PREPROCESSING
# Must match the training preprocessing:
# Resize shorter side to 256, center crop 224,
# convert RGB to tensor and ImageNet-normalize.
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")

    width, height = image.size

    if width < height:
        new_width = 256
        new_height = int(height * 256 / width)
    else:
        new_height = 256
        new_width = int(width * 256 / height)

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    left = (new_width - 224) // 2
    top = (new_height - 224) // 2

    image = image.crop(
        (left, top, left + 224, top + 224)
    )

    array = np.asarray(image, dtype=np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    array = (array - mean) / std
    array = np.transpose(array, (2, 0, 1))
    array = np.expand_dims(array, axis=0)

    return array.astype(np.float32)


# --------------------------------------------------
# IMAGE INPUT
# --------------------------------------------------

st.divider()

upload_tab, camera_tab = st.tabs(
    ["📁 Upload Image", "📸 Use Camera"]
)

with upload_tab:
    uploaded_file = st.file_uploader(
        "Choose a skin image",
        type=["jpg", "jpeg", "png"]
    )

with camera_tab:
    camera_file = st.camera_input("Take a skin photo")

image_file = uploaded_file or camera_file

# --------------------------------------------------
# ANALYSIS
# --------------------------------------------------

if image_file is not None:

    image = Image.open(image_file).convert("RGB")

    st.image(
        image,
        caption="Selected Skin Image",
        width=400
    )

    if st.button("🔍 Analyze Image", type="primary"):

        if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
            st.error("Model files are missing. Check the models folder.")

        else:
            try:
                with st.spinner("Analyzing image..."):

                    session, classes = load_model()

                    input_name = session.get_inputs()[0].name
                    input_data = preprocess_image(image)

                    outputs = session.run(
                        None,
                        {input_name: input_data}
                    )

                    logits = outputs[0][0]

                    # Convert model logits into probabilities.
                    exp_values = np.exp(logits - np.max(logits))
                    probabilities = exp_values / np.sum(exp_values)

                    predicted_index = int(np.argmax(probabilities))
                    predicted_class = classes[predicted_index]
                    confidence = float(probabilities[predicted_index]) * 100

                st.success("Image analysis completed!")

                st.subheader("📊 Analysis Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Model Prediction",
                        predicted_class.replace("_", " ").title()
                    )

                with col2:
                    st.metric(
                        "Model Score",
                        f"{confidence:.2f}%"
                    )

                st.write("### Class Scores")

                for label, score in zip(classes, probabilities):
                    st.write(
                        f"**{label.replace('_', ' ').title()}**"
                    )
                    st.progress(float(score))

                st.info(
                    "This is an experimental image-level classification. "
                    "It does not locate individual acne spots or dark spots."
                )

                report = f"""
DERMAVISION AI - EXPERIMENTAL REPORT

Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Model prediction: {predicted_class}
Model score: {confidence:.2f}%

Class scores:
"""

                for label, score in zip(classes, probabilities):
                    report += f"\n{label}: {score * 100:.2f}%"

                report += """

IMPORTANT:
This educational project is not a medical diagnostic tool.
The model has limited training and test data.
Predictions are not medically validated.
Please consult a qualified dermatologist for skin concerns.
"""

                st.download_button(
                    "📄 Download Analysis Report",
                    data=report,
                    file_name="dermavision_report.txt",
                    mime="text/plain"
                )

            except Exception as error:
                st.error(f"Analysis failed: {error}")

else:
    st.info("Upload an image or take a photo to begin.")

# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    "DermaVision AI is an educational research prototype, "
    "not a substitute for professional dermatological advice."
)
