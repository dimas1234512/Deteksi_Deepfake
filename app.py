import json
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "final_efficientnetb0_ffpp.keras"
METADATA_PATH = APP_DIR / "metadata_efficientnetb0_ffpp.json"
LOCAL_CASCADE_PATH = APP_DIR / "haarcascade_frontalface_default.xml"

st.set_page_config(
    page_title="Deteksi Citra Wajah Deepfake",
    page_icon="🔎",
    layout="centered",
)

st.title("Deteksi Citra Wajah Asli dan Deepfake")
st.caption(
    "Model EfficientNetB0 untuk klasifikasi citra wajah statis. "
    "Hasil merupakan prediksi model dan bukan verifikasi forensik mutlak."
)


@st.cache_resource(show_spinner="Memuat model...")
def load_model_and_metadata() -> tuple[tf.keras.Model, dict[str, Any]]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH.name}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"File metadata tidak ditemukan: {METADATA_PATH.name}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    required_keys = {"img_size", "class_names", "final_threshold"}
    missing_keys = required_keys.difference(metadata)
    if missing_keys:
        raise KeyError(
            "Metadata tidak lengkap. Kunci yang hilang: "
            + ", ".join(sorted(missing_keys))
        )

    class_names = metadata["class_names"]
    if class_names != ["fake", "real"]:
        raise ValueError(
            "Urutan class_names harus ['fake', 'real'] agar sesuai dengan model."
        )

    return model, metadata


def get_cascade_path() -> Path | None:
    """Mengutamakan XML lokal, lalu mencoba lokasi bawaan OpenCV."""
    if LOCAL_CASCADE_PATH.is_file():
        return LOCAL_CASCADE_PATH

    if cv2 is not None and hasattr(cv2, "data"):
        builtin_dir = getattr(cv2.data, "haarcascades", "")
        builtin_path = Path(builtin_dir) / "haarcascade_frontalface_default.xml"
        if builtin_path.is_file():
            return builtin_path

    return None


def crop_face_opencv(
    pil_img: Image.Image,
    margin: float = 0.35,
) -> tuple[Image.Image, bool, str | None]:
    """
    Memotong wajah terbesar. Jika OpenCV/Haar Cascade gagal, aplikasi tetap
    berjalan dan menggunakan citra penuh.
    """
    if cv2 is None:
        return pil_img, False, "OpenCV tidak berhasil diimpor."

    if not hasattr(cv2, "CascadeClassifier"):
        return pil_img, False, "Instalasi OpenCV tidak menyediakan CascadeClassifier."

    cascade_path = get_cascade_path()
    if cascade_path is None:
        return pil_img, False, "Berkas Haar Cascade tidak ditemukan."

    try:
        image_rgb = np.asarray(pil_img.convert("RGB"))
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

        face_cascade = cv2.CascadeClassifier(str(cascade_path))
        if face_cascade.empty():
            return pil_img, False, "Haar Cascade gagal dimuat."

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )

        if len(faces) == 0:
            return pil_img, False, "Wajah tidak terdeteksi."

        x, y, width, height = max(
            faces,
            key=lambda rect: int(rect[2]) * int(rect[3]),
        )

        margin_x = int(width * margin)
        margin_y = int(height * margin)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(image_rgb.shape[1], x + width + margin_x)
        y2 = min(image_rgb.shape[0], y + height + margin_y)

        cropped = image_rgb[y1:y2, x1:x2]
        if cropped.size == 0:
            return pil_img, False, "Area hasil crop kosong."

        return Image.fromarray(cropped), True, None
    except Exception as exc:
        return pil_img, False, f"Deteksi wajah gagal: {exc}"


def prepare_image(pil_img: Image.Image, img_size: tuple[int, int]) -> np.ndarray:
    """
    Model EfficientNetB0 pada notebook menerima nilai piksel 0-255.
    Tidak dilakukan pembagian 255 agar konsisten dengan proses pelatihan.
    """
    resized = pil_img.convert("RGB").resize(img_size)
    array = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(array, axis=0)


try:
    model, metadata = load_model_and_metadata()
    class_names = list(metadata["class_names"])
    img_size = tuple(int(value) for value in metadata["img_size"])
    threshold = float(metadata["final_threshold"])
except Exception as exc:
    st.error(f"Aplikasi gagal memuat model atau metadata: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Unggah citra wajah",
    type=["jpg", "jpeg", "png", "webp"],
)

use_face_crop = st.checkbox(
    "Gunakan deteksi dan crop wajah otomatis",
    value=True,
)

if uploaded_file is not None:
    try:
        original_image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"File tidak dapat dibaca sebagai gambar: {exc}")
        st.stop()

    st.image(original_image, caption="Citra masukan", use_container_width=True)

    if use_face_crop:
        analysis_image, face_found, crop_message = crop_face_opencv(original_image)
    else:
        analysis_image, face_found, crop_message = original_image, False, None

    if use_face_crop and crop_message:
        st.warning(f"{crop_message} Sistem menggunakan citra penuh.")

    crop_caption = "Citra hasil crop wajah" if face_found else "Citra yang dianalisis"
    st.image(analysis_image, caption=crop_caption, use_container_width=True)

    try:
        model_input = prepare_image(analysis_image, img_size)
        prediction = model.predict(model_input, verbose=0)
        probability_real = float(np.asarray(prediction).reshape(-1)[0])
    except Exception as exc:
        st.error(f"Prediksi gagal dijalankan: {exc}")
        st.stop()

    probability_real = float(np.clip(probability_real, 0.0, 1.0))
    predicted_index = 1 if probability_real >= threshold else 0
    predicted_label = class_names[predicted_index]
    confidence = probability_real if predicted_index == 1 else 1.0 - probability_real

    st.subheader("Hasil Deteksi")
    if predicted_label == "real":
        st.success("Prediksi: ASLI / REAL")
    else:
        st.error("Prediksi: DEEPFAKE / FAKE")

    metric_col_1, metric_col_2 = st.columns(2)
    metric_col_1.metric("Confidence", f"{confidence * 100:.2f}%")
    metric_col_2.metric("Threshold kelas real", f"{threshold:.2f}")

    st.write(f"Probabilitas kelas **real**: `{probability_real:.4f}`")
    st.write(f"Probabilitas kelas **fake**: `{1.0 - probability_real:.4f}`")

    with st.expander("Penjelasan keputusan"):
        st.write(
            f"Citra diklasifikasikan sebagai **real** apabila probabilitas kelas "
            f"real mencapai minimal {threshold:.2f}. Jika nilainya lebih rendah, "
            "citra diklasifikasikan sebagai **fake**."
        )

with st.expander("Status komponen aplikasi"):
    st.write(f"Model: `{MODEL_PATH.name}`")
    st.write(f"Ukuran input: `{img_size[0]} × {img_size[1]}`")
    st.write(f"Urutan kelas: `{class_names}`")
    st.write(f"Threshold: `{threshold:.2f}`")
    st.write(f"OpenCV tersedia: `{cv2 is not None}`")
    st.write(
        "CascadeClassifier tersedia: "
        f"`{bool(cv2 is not None and hasattr(cv2, 'CascadeClassifier'))}`"
    )
