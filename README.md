# Deteksi Deepfake — Versi Bersih

Paket ini sudah berisi seluruh file yang diperlukan untuk menjalankan aplikasi:

- `app.py`
- `final_efficientnetb0_ffpp.keras`
- `metadata_efficientnetb0_ffpp.json`
- `haarcascade_frontalface_default.xml`
- `requirements.txt`
- `.streamlit/config.toml`

Dataset dan notebook pelatihan tidak diperlukan untuk menjalankan prediksi.

## Deploy ke Streamlit Community Cloud

1. Ekstrak ZIP.
2. Unggah seluruh isi folder ke root repositori GitHub.
3. Buat aplikasi baru di Streamlit Community Cloud.
4. Pilih repositori tersebut dan tetapkan `app.py` sebagai entrypoint.
5. Gunakan Python 3.12 pada Advanced settings.
6. Deploy.

File model berukuran sekitar 52 MB, sehingga masih di bawah batas satu file GitHub biasa sebesar 100 MB.

## Menjalankan di komputer lokal

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Instal dan jalankan:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Konfigurasi model

- Ukuran input: 224 × 224 piksel
- Urutan kelas: `fake`, `real`
- Keluaran sigmoid: probabilitas kelas `real`
- Threshold kelas `real`: 0.78

Jika OpenCV atau Haar Cascade gagal, aplikasi tidak berhenti. Sistem akan memakai citra penuh sebagai fallback dan tetap menjalankan prediksi.
