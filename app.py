import json
import re
import string
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request
from nltk.corpus import stopwords

app = Flask(__name__, template_folder="templates")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# Stopwords diunduh oleh Dockerfile saat aplikasi dibangun.
stop_words = set(stopwords.words("indonesian"))

pressure_words = {
    "urgency": [
        "sekarang", "segera", "hari ini", "1x24 jam",
        "batas waktu", "terakhir", "dalam 24 jam",
        "limit waktu", "sekarang juga",
    ],
    "threat": [
        "dibekukan", "rekening diblokir", "akun dibekukan",
        "hangus", "tidak bisa digunakan", "diblokir",
        "dihapus", "pemblokiran", "penahanan",
        "akan disita", "penutupan akun", "ancaman hukum",
        "akan kami tindak", "pengadilan", "diblokir permanen",
        "dikenakan denda",
    ],
    "command": [
        "transfer", "bayar", "kirim", "klik", "buka link",
        "isi", "konfirmasi", "aktifkan", "hubungi",
        "laporkan", "verifikasi segera", "konfirmasi segera",
        "wajib bayar",
    ],
    "manipulation": [
        "khusus anda", "rahasia", "penting",
        "jangan abaikan", "untuk anda saja",
    ],
}

all_pressure_terms = {
    term
    for terms in pressure_words.values()
    for term in terms
}


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    return " ".join(word for word in text.split() if word not in stop_words)


def count_pressure_terms(text):
    text = text.lower()
    return sum(term in text for term in all_pressure_terms)


model_kategori = joblib.load(MODEL_DIR / "model_rf_kategori.pkl")
model_jenis = joblib.load(MODEL_DIR / "model_rf_jenis.pkl")
vectorizer = joblib.load(MODEL_DIR / "vectorizer_kategori.pkl")

with (REPORT_DIR / "report_kategori.json").open(encoding="utf-8") as file:
    report_kategori = json.load(file)

with (REPORT_DIR / "report_jenis.json").open(encoding="utf-8") as file:
    report_jenis = json.load(file)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    pesan = request.form.get("pesan", "").strip()
    if not pesan:
        return "Masukkan teks SMS terlebih dahulu.", 400

    # Fitur terakhir adalah jumlah istilah tekanan dalam pesan asli.
    tfidf = vectorizer.transform([clean_text(pesan)])
    pressure = count_pressure_terms(pesan)
    final_input = np.hstack((tfidf.toarray(), [[pressure]]))

    kategori = str(model_kategori.predict(final_input)[0])
    jenis = "-"
    metrik_jenis = {}
    akurasi_jenis = 0

    if kategori in ("Spam_Baik", "Spam_Merugikan"):
        jenis = str(model_jenis.predict(final_input)[0])
        metrik_jenis = report_jenis.get(jenis, {})
        akurasi_jenis = report_jenis.get("__accuracy__", 0)

    probabilitas = model_kategori.predict_proba(final_input)[0]
    confidence_kategori = {
        str(label): float(score)
        for label, score in zip(model_kategori.classes_, probabilitas)
    }

    return render_template(
        "index.html",
        pesan=pesan,
        hasil_kategori=kategori,
        hasil_jenis=jenis,
        metrik_kategori=report_kategori.get(kategori, {}),
        metrik_jenis=metrik_jenis,
        akurasi_kategori=report_kategori.get("__accuracy__", 0),
        akurasi_jenis=akurasi_jenis,
        confidence_kategori=confidence_kategori,
    )


if __name__ == "__main__":
    app.run()