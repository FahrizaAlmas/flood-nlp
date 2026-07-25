"""
api.py
======
Web API buat model deteksi bencana + ekstraksi lokasi.
Ini yang nanti dipanggil sama Golang gateway & frontend.

Endpoint:
  GET  /health                       → cek API hidup
  POST /prediksi                     → 1 teks masuk, hasil klasifikasi + lokasi keluar
  POST /proses-file                  → upload CSV, proses semua, balikin data heatmap
  GET  /choropleth                   → data agregat per provinsi buat peta
  GET  /datasets                     → daftar semua dataset yang udah pernah diimport
  GET  /dataset/{nama_dataset}/tweets → isi tweet dari satu dataset tertentu
"""

from database import ambil_semua_titik, simpan_hasil, ambil_daftar_dataset, ambil_tweet_dataset
from agregat_provinsi import agregat_ke_provinsi, detail_per_provinsi
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import io
from agregat_provinsi import agregat_ke_provinsi
from proses_tweet import proses_tweet

app = FastAPI(title="Deteksi Bencana API")

# ini biar frontend (beda port) boleh manggil API ini
# tanpa ini browser bakal nolak karena beda origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# bentuk data yang dikirim ke endpoint /prediksi
class TeksInput(BaseModel):
    teks: str


# cek API hidup atau engga
@app.get("/health")
def health():
    return {"status": "ok", "pesan": "API deteksi bencana jalan"}


# prediksi 1 teks
@app.post("/prediksi")
def prediksi(data: TeksInput):
    hasil = proses_tweet(data.teks)
    return hasil


# upload file CSV, proses semua barisnya
# nama_dataset itu opsional, kalo user ga isi ya kepake nama filenya aja
@app.post("/proses-file")
async def proses_file(file: UploadFile = File(...), nama_dataset: str = Form(None)):
    # baca file yang diupload
    isi = await file.read()

    # kalo kolom nama dataset dikosongin di form, pake nama file aja biar tetep ada penandanya
    if not nama_dataset or not nama_dataset.strip():
        nama_dataset = file.filename

    # deteksi tipe file dari namanya
    nama = file.filename.lower()
    if nama.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(isi))
    elif nama.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(isi))
    else:
        return {"error": "File harus .csv atau .xlsx"}

    # cari kolom yang isinya teks
    # coba beberapa nama kolom yang umum dipakai
    kolom_teks = None
    for kandidat in ["full_text", "text", "teks", "tweet", "chat", "isi"]:
        if kandidat in df.columns:
            kolom_teks = kandidat
            break

    if kolom_teks is None:
        return {
            "error": "Ga nemu kolom teks",
            "kolom_tersedia": list(df.columns),
            "petunjuk": "Kolom teks harus bernama: full_text/text/teks/tweet/chat"
        }

    # proses tiap baris
    hasil_semua = []
    titik_heatmap = []

    for teks in df[kolom_teks].dropna():
        hasil = proses_tweet(str(teks))
        hasil_semua.append(hasil)

        # kumpulin titik yang ada lokasinya buat heatmap
        for lok in hasil["lokasi"]:
            titik_heatmap.append({
                "bencana": hasil["bencana"],
                "lokasi":  lok["nama"],
                "lat":     lok["lat"],
                "lon":     lok["lon"],
            })
            # simpan ke database biar kebaca choropleth, sekalian
            # dicap nama datasetnya biar bisa dipisah-pisah nanti
            simpan_hasil(
                teks=hasil["teks"],
                bencana=hasil["bencana"],
                confidence=hasil["confidence"],
                lokasi_nama=lok["nama"],
                lat=lok["lat"],
                lon=lok["lon"],
                dataset_nama=nama_dataset
            )

    # hitung ringkasan
    from collections import Counter
    sebaran = dict(Counter(h["bencana"] for h in hasil_semua))

    return {
        "nama_dataset":    nama_dataset,
        "total_diproses":  len(hasil_semua),
        "total_titik":     len(titik_heatmap),
        "sebaran_bencana": sebaran,
        "titik_heatmap":   titik_heatmap,
        "detail":          hasil_semua[:50],  # 50 pertama aja biar ga kegedean
    }


# data buat choropleth: jumlah bencana per provinsi
@app.get("/choropleth")
def choropleth():
    # ambil semua titik dari database
    titik = ambil_semua_titik()
    # agregat ke level provinsi
    per_provinsi = agregat_ke_provinsi(titik)
    return per_provinsi


# daftar semua dataset yang udah pernah diimport, lengkap sama jumlah tweet-nya
@app.get("/datasets")
def datasets():
    return ambil_daftar_dataset()


# isi tweet dari satu dataset tertentu, dipake pas user klik salah
# satu dataset di sidebar buat liat detail tweet-nya
@app.get("/dataset/{nama_dataset}/tweets")
def dataset_tweets(nama_dataset: str):
    return ambil_tweet_dataset(nama_dataset)


# detail lengkap satu provinsi: breakdown kota, persentase, daftar tweet
@app.get("/provinsi/{nama_provinsi}/detail")
def provinsi_detail(nama_provinsi: str):
    titik = ambil_semua_titik()
    return detail_per_provinsi(titik, nama_provinsi)