"""
ekstrak_lokasi.py
=================
Ekstraksi lokasi dari tweet pake GAZETTEER MATCHING -- cocokin
kata di teks sama daftar nama wilayah Indonesia. Bukan NER/ML,
cuma pencocokan langsung, tapi cukup akurat buat level kota-provinsi.
"""

import json
import re
import os
DATA_DIR = os.getenv("DATA_DIR", "../../data")


def load_gazetteer():
    """Load daftar kabupaten/kota + provinsi Indonesia.
    Return: dict nama_lokasi → {lat, lon, tipe}"""
    gazetteer = {}

    # kabupaten/kota
    with open(f"{DATA_DIR}/gazetteer/regencies.json", "r", encoding="utf-8") as f:
        regencies = json.load(f)

    for item in regencies:
        # "KOTA MEDAN" → "medan", "KABUPATEN BOGOR" → "bogor"
        nama = item["name"].lower()
        nama = nama.replace("kota ", "").replace("kabupaten ", "")
        nama = nama.replace("administrasi ", "").strip()

        gazetteer[nama] = {
            "lat":  float(item["latitude"]),
            "lon":  float(item["longitude"]),
            "tipe": "kabupaten_kota",
            "nama_asli": item["name"],
        }

    # provinsi
    with open(f"{DATA_DIR}/gazetteer/provinces.json", "r", encoding="utf-8") as f:
        provinces = json.load(f)

    for item in provinces:
        nama = item["name"].lower().strip()
        gazetteer[nama] = {
            "lat":  float(item["latitude"]),
            "lon":  float(item["longitude"]),
            "tipe": "provinsi",
            "nama_asli": item["name"],
        }

    return gazetteer


def ekstrak_lokasi(teks, gazetteer):
    """Cari nama lokasi di teks. Cek gabungan 2 kata dulu (buat
    provinsi kayak 'kalimantan barat'), baru kata tunggal."""
    teks = teks.lower()
    teks = re.sub(r"[^\w\s]", " ", teks)
    kata_kata = teks.split()

    lokasi_ditemukan = []
    sudah_ada = set()

    # cek 2 kata gabungan dulu (prioritas)
    for i in range(len(kata_kata) - 1):
        dua_kata = kata_kata[i] + " " + kata_kata[i + 1]
        if dua_kata in gazetteer and dua_kata not in sudah_ada:
            info = gazetteer[dua_kata]
            lokasi_ditemukan.append({
                "nama": info["nama_asli"],
                "lat":  info["lat"],
                "lon":  info["lon"],
                "tipe": info["tipe"],
            })
            sudah_ada.add(dua_kata)
            sudah_ada.add(kata_kata[i])       # biar gak dicek ulang sebagai kata tunggal
            sudah_ada.add(kata_kata[i + 1])

    # baru cek kata tunggal
    for kata in kata_kata:
        if kata in gazetteer and kata not in sudah_ada:
            info = gazetteer[kata]
            lokasi_ditemukan.append({
                "nama": info["nama_asli"],
                "lat":  info["lat"],
                "lon":  info["lon"],
                "tipe": info["tipe"],
            })
            sudah_ada.add(kata)

    return lokasi_ditemukan


# TES cepat
if __name__ == "__main__":
    print("Memuat gazetteer...")
    gazetteer = load_gazetteer()
    print(f"Total wilayah dimuat: {len(gazetteer)}")

    tweet_uji = [
        "banjir parah melanda kota medan dan sekitarnya",
        "gempa mengguncang cianjur terasa sampai bandung",
        "kebakaran hutan di kalimantan barat semakin meluas",
        "longsor menutup akses jalan di bogor",
        "banjir bandang di palu sulawesi tengah",
        "tweet tanpa lokasi apapun di sini",
    ]

    print("\n" + "=" * 60)
    print("UJI EKSTRAKSI LOKASI")
    print("=" * 60)

    for tweet in tweet_uji:
        lokasi = ekstrak_lokasi(tweet, gazetteer)
        print(f"\nTweet: {tweet}")
        if lokasi:
            for lok in lokasi:
                print(f"  → {lok['nama']:30} ({lok['lat']:.4f}, {lok['lon']:.4f}) [{lok['tipe']}]")
        else:
            print(f"  → (tidak ada lokasi terdeteksi)")