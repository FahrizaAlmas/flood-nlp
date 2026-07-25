"""
Ngubah data deteksi per-kota jadi agregat per-provinsi,
buat choropleth map. Tiap kota dipetakan ke provinsinya,
terus dijumlain.
"""

import json
import os

DATA_DIR = os.getenv("DATA_DIR", "../../data")

# mapping nama provinsi gazetteer → nama di GeoJSON
# cuma yang beda ejaan, sisanya auto uppercase
MAPPING_KHUSUS = {
    "DI YOGYAKARTA": "Daerah Istimewa Yogyakarta",
}


def bikin_peta_kota_ke_provinsi():
    """
    Bikin kamus: nama kota (uppercase) → nama provinsi (format GeoJSON).
    Dipakai buat tau tiap kota masuk provinsi mana.
    """
    # baca provinsi: id → nama
    with open(f"{DATA_DIR}/gazetteer/provinces.json", "r", encoding="utf-8") as f:
        provinsi_list = json.load(f)
    id_ke_provinsi = {p["id"]: p["name"] for p in provinsi_list}

    # baca kota: nama → province_id
    with open(f"{DATA_DIR}/gazetteer/regencies.json", "r", encoding="utf-8") as f:
        kota_list = json.load(f)

    peta = {}
    for kota in kota_list:
        nama_kota = kota["name"].upper()
        prov_nama = id_ke_provinsi.get(kota["province_id"], "")
        # ubah ke format GeoJSON (Title Case atau mapping khusus)
        prov_geojson = format_nama_provinsi(prov_nama)
        peta[nama_kota] = prov_geojson

    # provinsi bisa langsung jadi kunci.. (kalau lokasi udah level provinsi)
    for p in provinsi_list:
        nama_prov = p["name"].upper()
        peta[nama_prov] = format_nama_provinsi(p["name"])

    return peta


def format_nama_provinsi(nama_upper):
    """Ubah 'JAWA BARAT' → 'Jawa Barat', handle kasus khusus."""
    if nama_upper in MAPPING_KHUSUS:
        return MAPPING_KHUSUS[nama_upper]
    # Title Case: SULAWESI TENGAH → Sulawesi Tengah
    # tapi DKI tetap DKI
    hasil = nama_upper.title()
    hasil = hasil.replace("Dki", "DKI")
    return hasil


# peta global, dibuat sekali
PETA_KOTA_PROVINSI = bikin_peta_kota_ke_provinsi()


def agregat_ke_provinsi(list_deteksi):
    """
    Terima list hasil deteksi (per kota), balikin jumlah per provinsi.
    list_deteksi: [{"lokasi_nama": "KOTA MEDAN", "bencana": "banjir"}, ...]
    return: {"Sumatera Utara": {"total": 5, "banjir": 3, "gempa": 2}, ...}
    """
    hasil = {}
    for item in list_deteksi:
        kota = (item.get("lokasi_nama") or item.get("lokasi") or "").upper()
        bencana = item.get("bencana", "")
        provinsi = PETA_KOTA_PROVINSI.get(kota)
        if not provinsi:
            continue

        if provinsi not in hasil:
            hasil[provinsi] = {"total": 0}
        hasil[provinsi]["total"] += 1
        hasil[provinsi][bencana] = hasil[provinsi].get(bencana, 0) + 1

    return hasil

def detail_per_provinsi(list_deteksi, nama_provinsi_target):
    """Bongkar data satu provinsi jadi lebih detail: breakdown
    per kota/kabupaten, persentase tiap kategori, sama daftar
    tweet asli yang kepetain ke provinsi ini."""
    tweet_provinsi = []
    breakdown_kota = {}      # {nama_kota: {total, banjir, gempa, ...}}
    breakdown_kategori = {}  # {bencana: jumlah}

    for item in list_deteksi:
        kota = (item.get("lokasi_nama") or "").upper()
        provinsi = PETA_KOTA_PROVINSI.get(kota)
        if provinsi != nama_provinsi_target:
            continue

        bencana = item.get("bencana", "")

        tweet_provinsi.append({
            "teks":        item.get("teks", ""),
            "bencana":     bencana,
            "confidence":  item.get("confidence", 0),
            "lokasi_nama": item.get("lokasi_nama"),
        })

        if kota not in breakdown_kota:
            breakdown_kota[kota] = {"total": 0}
        breakdown_kota[kota]["total"] += 1
        breakdown_kota[kota][bencana] = breakdown_kota[kota].get(bencana, 0) + 1

        breakdown_kategori[bencana] = breakdown_kategori.get(bencana, 0) + 1

    total = len(tweet_provinsi)

    # itung persentase tiap kategori dari total provinsi ini
    persentase = {}
    for kat, jml in breakdown_kategori.items():
        persentase[kat] = round(jml / total * 100, 1) if total else 0

    # urutin kota dari yang paling banyak tweet-nya
    daftar_kota = [{"nama": k, **v} for k, v in breakdown_kota.items()]
    daftar_kota.sort(key=lambda x: x["total"], reverse=True)

    return {
        "provinsi":            nama_provinsi_target,
        "total":               total,
        "breakdown_kategori":  breakdown_kategori,
        "persentase_kategori": persentase,
        "breakdown_kota":      daftar_kota,
        "tweets":              tweet_provinsi,
    }

# tes
if __name__ == "__main__":
    print(f"Total kota termapping: {len(PETA_KOTA_PROVINSI)}")
    print("\nContoh mapping:")
    for kota in ["KOTA MEDAN", "KABUPATEN CIANJUR", "KOTA BANDUNG", "DI YOGYAKARTA"]:
        print(f"  {kota} → {PETA_KOTA_PROVINSI.get(kota, '(tidak ketemu)')}")

    # tes agregat
    dummy = [
        {"lokasi_nama": "KOTA MEDAN", "bencana": "banjir"},
        {"lokasi_nama": "KOTA BANDUNG", "bencana": "gempa"},
        {"lokasi_nama": "KABUPATEN CIANJUR", "bencana": "gempa"},
    ]
    print("\nTes agregat:")
    hasil = agregat_ke_provinsi(dummy)
    for prov, data in hasil.items():
        print(f"  {prov}: {data}")