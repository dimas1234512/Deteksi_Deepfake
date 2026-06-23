
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("final_efficientnetb0_ffpp.keras")
METADATA_PATH = Path("metadata_efficientnetb0_ffpp.json")

st.set_page_config(page_title="Deteksi Citra Wajah Deepfake", layout="centered")
st.title("Aplikasi Deteksi Citra Wajah Asli dan Deepfake")
st.write("Unggah gambar wajah untuk dianalisis oleh model.")

@st.cache_resource
def load_model_and_metadata():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)
    return model, metadata

def crop_face_opencv(pil_img, margin=0.35):
    img_rgb = np.array(pil_img.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) == 0:
        return pil_img, False

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])

    mx = int(w * margin)
    my = int(h * margin)

    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(img_rgb.shape[1], x + w + mx)
    y2 = min(img_rgb.shape[0], y + h + my)

    cropped = img_rgb[y1:y2, x1:x2]
    return Image.fromarray(cropped), True

try:
    model, metadata = load_model_and_metadata()
    class_names = metadata["class_names"]
    img_size = tuple(metadata["img_size"])
    threshold = float(metadata.get("best_threshold_by_f1", 0.78))
except Exception as e:
    st.error(f"Gagal memuat model/metadata: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    st.image(pil_img, caption="Gambar asli", use_container_width=True)

    use_crop = st.checkbox("Gunakan deteksi dan crop wajah otomatis", value=True)

    if use_crop:
        analysis_img, face_found = crop_face_opencv(pil_img)
    else:
        analysis_img, face_found = pil_img, False

    st.image(analysis_img, caption="Gambar yang dianalisis", use_container_width=True)

    arr = np.array(analysis_img.resize(img_size)).astype("float32")
    arr = np.expand_dims(arr, axis=0)

    prob_class_1 = float(model.predict(arr, verbose=0)[0][0])
    pred_idx = 1 if prob_class_1 >= threshold else 0
    pred_label = class_names[pred_idx]

    st.subheader("Hasil Deteksi")
    st.write(f"Prediksi: **{pred_label.upper()}**")
    st.write(f"Probabilitas class 1 ({class_names[1]}): **{prob_class_1:.4f}**")
    st.write(f"Threshold: **{threshold:.2f}**")

    if use_crop and not face_found:
        st.warning("Wajah tidak terdeteksi oleh OpenCV. Sistem memakai gambar penuh.")

    st.info(
        "Catatan: hasil ini adalah prediksi model berdasarkan dataset pelatihan. "
        "Untuk penggunaan nyata, model perlu diuji dengan data eksternal."
    )
