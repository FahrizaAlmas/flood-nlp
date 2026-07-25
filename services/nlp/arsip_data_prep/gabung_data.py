import json
import re
import pandas as pd

# ===== BACA DATA YANG ADA =====

with open("../../data/processed/dataset_bersih.json", "r", encoding="utf-8") as f:
    data_utama = json.load(f)

df_baru = pd.read_csv("../../data/raw/data_twitter.csv")

print(f"Data utama  : {len(data_utama)}")
print(f"Data baru   : {len(df_baru)}")


# ===== FUNGSI BERSIHKAN TEKS =====

def bersihkan_teks(teks):
    teks = re.sub(r"http\S+|www\S+", "", str(teks))
    teks = re.sub(r"@\w+", "", teks)
    teks = re.sub(r"#\w+", "", teks)
    teks = re.sub(r"[^\w\s]", " ", teks)
    teks = re.sub(r"\d+", "", teks)
    teks = teks.lower()
    teks = " ".join(teks.split())
    return teks


# ===== MAPPING SENTIMENT → STATUS SURVIVOR =====

mapping_status = {
    "Positif": "aman",
    "Netral":  "tidak_diketahui",
    "Negatif": "butuh_bantuan",
}


# ===== GABUNGKAN =====

data_tambahan = []

for _, row in df_baru.iterrows():
    teks_bersih = bersihkan_teks(row["chat"])

    # Skip kalau teks terlalu pendek
    if len(teks_bersih.split()) < 3:
        continue

    status = mapping_status.get(row["rate"], "tidak_diketahui")

    data_tambahan.append({
        "teks_asli":    row["chat"],
        "teks_bersih":  teks_bersih,
        "label":        "banjir",       # semua data ini tentang banjir
        "status":       status,         # kondisi survivor
        "augmented":    False,
    })

print(f"Data tambahan valid: {len(data_tambahan)}")


# ===== TAMBAHKAN STATUS KE DATA UTAMA =====
# Data utama belum punya kolom status, kita tambahkan default

for item in data_utama:
    if "status" not in item:
        item["status"] = "tidak_diketahui"


# Gabung Semua

data_gabungan = data_utama + data_tambahan

print(f"\nTotal setelah digabung: {len(data_gabungan)}")

# Cek distribusi label
from collections import Counter
print("\nDistribusi label bencana:")
labels = Counter(d["label"] for d in data_gabungan)
for label, jumlah in labels.most_common():
    bar = "█" * (jumlah // 40)
    print(f"  {label:20} {jumlah:4}  {bar}")

print("\nDistribusi status survivor:")
status_dist = Counter(d["status"] for d in data_gabungan)
for status, jumlah in status_dist.most_common():
    print(f"  {status:20} {jumlah:4}")


# ===== SIMPAN =====

with open("../../data/processed/dataset_gabungan.json", "w", encoding="utf-8") as f:
    json.dump(data_gabungan, f, ensure_ascii=False, indent=2)

print("\nTersimpan di data/processed/dataset_gabungan.json")