# 🌊 Sistem Deteksi & Pemetaan Bencana Alam Indonesia

Sistem *text mining* yang mengklasifikasikan jenis bencana alam dari teks Twitter/X menggunakan **Bi-LSTM**, mengekstrak lokasi kejadian lewat **gazetteer matching**, dan memvisualisasikan sebarannya dalam **choropleth map** interaktif — dibungkus dalam arsitektur *microservices* yang berjalan lewat satu perintah Docker.

> Dikembangkan sebagai Tugas Akhir (Skripsi), Universitas Budi Luhur — 2026

![Status](https://img.shields.io/badge/status-selesai-brightgreen)
![Akurasi](https://img.shields.io/badge/akurasi_model-98.9%25-blue)

---

## 📸 Tampilan



<img width="1366" height="768" alt="Screenshot (94)" src="https://github.com/user-attachments/assets/5ee2e981-a63c-4159-ba20-8033536c394d" />
<img width="1366" height="768" alt="Screenshot (86)" src="https://github.com/user-attachments/assets/922144d4-5b64-48f1-9bc3-4bd0e0b5bfdc" />
<img width="1366" height="768" alt="Screenshot (77)" src="https://github.com/user-attachments/assets/6c5a132b-a415-46bc-b2d8-6fffe2ef946a" />

---

## ✨ Fitur

- **Deteksi satu tweet** — klasifikasi langsung dengan tingkat keyakinan
- **Impor dataset** — upload CSV/Excel, diproses otomatis baris per baris
- **Choropleth map interaktif** — intensitas bencana per provinsi, hover untuk detail
- **Panel detail provinsi** — breakdown per kota/kabupaten + daftar tweet asli
- **Manajemen dataset** — lihat, kelompokkan, dan hapus dataset per sesi impor
- **Filter per kategori bencana** — banjir, gempa bumi, kebakaran, tanah longsor

---

## 🧠 Model

| Metrik          | Nilai                                                    |
|-----------------|----------------------------------------------------------|
| Akurasi         | **98,9%**                                                |
| Macro F1-score  | 0,989                                                    |
| Jumlah data     | 5.080 tweet (data asli, tanpa augmentasi)                |
| Kategori        | Banjir, Gempa Bumi, Kebakaran, Tanah Longsor             |
| Arsitektur      | Bidirectional LSTM (embedding 100d, hidden 128, 2 layer) |

Ekstraksi lokasi memakai *gazetteer matching* terhadap 548 wilayah administratif Indonesia (514 kabupaten/kota + 34 provinsi), sebagai alternatif *Named Entity Recognition* yang membutuhkan dataset beranotasi yang belum tersedia luas untuk domain ini.

---

## 🏗️ Arsitektur

```
┌──────────────── ─┐       ┌──────────────┐       ┌─── ────────────────┐
│ Frontend         │─── ─▶│ API Gateway  │─────▶ │ NLP Service        │
│ (HTML/JS/Leaflet)│       │ (Golang)     │       │ (Python/FastAPI)   │
└───────────────── ┘       └──────┬───────┘       │ Bi-LSTM + Gazetteer│
                                  │              └──────────┬─────────┘
                                  ▼                         ▼
                          ┌────────────────────────────────────┐
                          │  PostgreSQL + PostGIS              │
                          └────────────────────────────────────┘
```

Seluruh layanan dijalankan lewat **Docker Compose** — satu perintah, tanpa instalasi manual Python/Go/PostgreSQL.

**Tech stack:**
- **ML**: Python, PyTorch, scikit-learn
- **Backend API**: FastAPI (Python), Golang
- **Database**: PostgreSQL + PostGIS (data geospasial)
- **Frontend**: HTML/CSS/JavaScript, Leaflet.js
- **Infrastruktur**: Docker, Docker Compose

---

## 🚀 Cara Menjalankan

Cuma butuh [Docker](https://www.docker.com/products/docker-desktop/) terinstall.

```bash
git clone https://github.com/USERNAME/flood-nlp.git
cd flood-nlp
docker compose up --build
```

Buka `http://localhost:3000` setelah build selesai.

---

## 📁 Struktur Proyek

```
flood-nlp/
├── services/
│   ├── nlp/              # Python FastAPI + model Bi-LSTM
│   │   ├── api.py             # endpoint utama
│   │   ├── bilstm_model.py    # arsitektur model
│   │   ├── proses_tweet.py    # pipeline klasifikasi + ekstraksi lokasi
│   │   ├── ekstrak_lokasi.py  # gazetteer matching
│   │   ├── training/          # script training model
│   │   └── arsip_data_prep/   # riwayat tahapan praproses data
│   └── api/               # Golang API Gateway
├── frontend/              # dashboard web
├── data/
│   ├── gazetteer/         # basis data wilayah administratif
│   └── processed/         # dataset final training
└── docker-compose.yml
```

---

## 📊 Metodologi Singkat

Mengikuti kerangka *Knowledge Discovery in Databases* (KDD): seleksi data → praproses → transformasi → penambangan data (Bi-LSTM) → interpretasi (choropleth) → evaluasi. Detail lengkap metodologi, hasil pengujian, dan pembahasan tersedia di laporan tugas akhir (tidak disertakan dalam repositori ini).

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan akademik. Bebas dipakai sebagai referensi, mohon cantumkan atribusi jika digunakan kembali.

---

## 🙋 Kontak

Almas Ikbar Fahriza — almasfahrizacde@gmail.com
