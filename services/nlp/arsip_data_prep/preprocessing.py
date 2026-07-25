import json
import re

# Langkah 1 = Baca Data Asli

with open("../../data/raw/dataset-rm.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total tweet: {len(data)}")
print(f"\nContoh data mentah:")
print(data[0]["text"])
print(data[1]["text"])


# Langkah 2 = Bersihin Data

def bersihkan_teks(teks):
    # Hapus URL
    teks = re.sub(r"http\S+|www\S+", "", teks)

    # Hapus mention (@username)
    teks = re.sub(r"@\w+", "", teks)

    # Hapus hashtag (#banjir2025, dsb)
    teks = re.sub(r"#\w+", "", teks)

    # Hapus emoji dan karakter non-latin
    teks = re.sub(r"[^\w\s]", " ", teks)

    # Hapus angka
    teks = re.sub(r"\d+", "", teks)

    # Ubah semua huruf jadi kecil
    teks = teks.lower()

    # Hapus spasi berlebih
    teks = " ".join(teks.split())

    return teks


# Langkah 3 = Test fungsi pembersih

contoh_kotor = [
    "Banjir!!! di Jakarta 😭 #banjir2025 https://t.co/xxxxx",
    "@BNPB_Indonesia TOLONG!! Gempa 6.2 SR guncang Cianjur!!",
    "LONGSOR di Puncak... akses jalan TERTUTUP total",
]

print("\n--- Test Cleaning ---")
for teks in contoh_kotor:
    bersih = bersihkan_teks(teks)
    print(f"Kotor : {teks}")
    print(f"Bersih: {bersih}")
    print()


# ===== LANGKAH 4: Labeling otomatis =====

# Kamus kata kunci per kategori bencana
kata_kunci = {
    "banjir":         ["banjir", "banjir bandang", "genangan", "terendam", "banjir rob"],
    "gempa":          ["gempa", "gempa bumi", "guncang", "magnitudo", "sr"],
    "longsor":        ["longsor", "tanah longsor", "material longsor"],
    "tsunami":        ["tsunami", "gelombang tinggi"],
    "kebakaran":      ["kebakaran", "karhutla", "kebakaran hutan", "terbakar"],
    "gunung_meletus": ["erupsi", "meletus", "vulkanik", "abu vulkanik"],
}

def labeli_tweet(teks_bersih):
    for label, keywords in kata_kunci.items():
        for kw in keywords:
            if kw in teks_bersih:
                return label
    return None  # tidak relevan, akan kita buang


# ===== LANGKAH 5: Proses semua data =====

data_bersih = []

for item in data:
    teks_asli = item["text"]
    teks_bersih = bersihkan_teks(teks_asli)

    # Skip kalau teks terlalu pendek setelah dibersihkan
    if len(teks_bersih.split()) < 3:
        continue

    label = labeli_tweet(teks_bersih)

    # Skip kalau tidak ada label yang cocok
    if label is None:
        continue

    data_bersih.append({
        "teks_asli":  teks_asli,
        "teks_bersih": teks_bersih,
        "label":      label,
    })


# ===== LANGKAH 6: Lihat hasilnya =====

print(f"Total data mentah  : {len(data)}")
print(f"Total data bersih  : {len(data_bersih)}")
print(f"Data terbuang      : {len(data) - len(data_bersih)}")

print("\nDistribusi label:")
from collections import Counter
labels = [d["label"] for d in data_bersih]
for label, jumlah in Counter(labels).most_common():
    bar = "█" * (jumlah // 20)
    print(f"  {label:20} {jumlah:4}  {bar}")

print("\nContoh hasil:")
for item in data_bersih[:3]:
    print(f"  Label : {item['label']}")
    print(f"  Bersih: {item['teks_bersih']}")
    print()
    
    
    #  SIMPAN DATA BERSIH 
import os

os.makedirs("../../data/processed", exist_ok=True)

with open("../../data/processed/dataset_bersih.json", "w", encoding="utf-8") as f:
    json.dump(data_bersih, f, ensure_ascii=False, indent=2)

print(f"\nData bersih disimpan ke data/processed/dataset_bersih.json")