# Jadi Saya kedatangana tiga file berisi dataset yang berjumlah banyak
import pandas as pd
import re
import json
import random
from collections import Counter

# Bersihin Txt

def bersihkan_teks(teks):
    teks = re.sub(r"http\S+|www\S+", "", str(teks))
    teks = re.sub(r"@\w+", "", teks)
    teks = re.sub(r"#\w+", "", teks)
    teks = re.sub(r"[^\w\s]", " ", teks)
    teks = re.sub(r"\d+", "", teks)
    teks = teks.lower()
    teks = " ".join(teks.split())
    return teks

# Proses fire-preprocessed.csv

print("Memproses fire.csv...")
df_fire = pd.read_csv("../../data/raw/fire-preprocessed.csv")

data_kebakaran = []
for _, row in df_fire.iterrows():
    teks_bersih = bersihkan_teks(row["full_text"])

    # Filter: minimal 3 kata dan mengandung kata kunci
    kata_kunci = ["kebakaran", "terbakar", "karhutla", "kebakaran hutan"]
    if len(teks_bersih.split()) < 3:
        continue
    if not any(k in teks_bersih for k in kata_kunci):
        continue

    data_kebakaran.append({
        "teks_asli":   row["full_text"],
        "teks_bersih": teks_bersih,
        "label":       "kebakaran",
        "status":      "tidak_diketahui",
        "augmented":   False,
    })

print(f"Kebakaran valid: {len(data_kebakaran)}")

# Ambil 600 sampel acak
random.seed(42)
if len(data_kebakaran) > 600:
    data_kebakaran = random.sample(data_kebakaran, 600)
print(f"Diambil: {len(data_kebakaran)} sampel")


# ===== PROSES FLOOD =====

print("\nMemproses flood-preprocessed.csv...")
df_flood = pd.read_csv("../../data/raw/flood-preprocessed.csv")

data_banjir = []
for _, row in df_flood.iterrows():
    teks_bersih = bersihkan_teks(row["full_text"])

    kata_kunci = ["banjir", "banjir bandang", "terendam", "genangan", "banjir rob"]
    if len(teks_bersih.split()) < 3:
        continue
    if not any(k in teks_bersih for k in kata_kunci):
        continue

    data_banjir.append({
        "teks_asli":   row["full_text"],
        "teks_bersih": teks_bersih,
        "label":       "banjir",
        "status":      "tidak_diketahui",
        "augmented":   False,
    })

print(f"Banjir valid: {len(data_banjir)}")

random.seed(42)
if len(data_banjir) > 600:
    data_banjir = random.sample(data_banjir, 600)
print(f"Diambil: {len(data_banjir)} sampel")


# PROSES EARTHQUAKE , Not all of them

print("\nMemproses earthquake-preprocessed.csv...")
df_eq = pd.read_csv("../../data/raw/earthquake-preprocessed.csv")

data_gempa = []
for _, row in df_eq.iterrows():
    teks_bersih = bersihkan_teks(row["full_text"])
    if len(teks_bersih.split()) < 3:
        continue
    data_gempa.append({
        "teks_asli":   row["full_text"],
        "teks_bersih": teks_bersih,
        "label":       "gempa",
        "status":      "tidak_diketahui",
        "augmented":   False,
    })

# Ambil 200 saja karena gempa sudah banyak
random.seed(42)
if len(data_gempa) > 200:
    data_gempa = random.sample(data_gempa, 200)
print(f"Gempa diambil: {len(data_gempa)} sampel")

# ===== GABUNG KE DATASET FINAL =====

with open("../../data/processed/dataset_final.json", "r", encoding="utf-8") as f:
    data_existing = json.load(f)

print(f"\nDataset existing: {len(data_existing)}")

data_baru = data_kebakaran + data_banjir + data_gempa
data_gabung = data_existing + data_baru

# Hapus duplikat
seen = set()
data_unik = []
for item in data_gabung:
    teks = item["teks_bersih"]
    if teks not in seen:
        seen.add(teks)
        data_unik.append(item)

print(f"Setelah gabung  : {len(data_gabung)}")
print(f"Setelah dedup   : {len(data_unik)}")

# Distribusi akhir
print("\nDistribusi label:")
labels = Counter(d["label"] for d in data_unik)
for label, jumlah in labels.most_common():
    bar = "█" * (jumlah // 40)
    print(f"  {label:20} {jumlah:4}  {bar}")

# Simpan
with open("../../data/processed/dataset_final.json", "w", encoding="utf-8") as f:
    json.dump(data_unik, f, ensure_ascii=False, indent=2)

print(f"\nDataset final tersimpan: {len(data_unik)} data")