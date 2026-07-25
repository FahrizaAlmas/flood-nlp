"""
buat_dataset_4kelas.py
======================
Membuat dataset final dengan 4 kategori bencana paling dominan.
Input  : dataset_asli.json
Output : dataset_4kelas.json

Keputusan: tsunami (132 data) dan gunung_meletus (11 data) dibuang
karena kelangkaan data menyebabkan model belajar pola yang salah.
Fokus pada 4 bencana dengan data kuat dan paling sering terjadi
di Indonesia menurut data BNPB: banjir, gempa, kebakaran, longsor.
"""

import json
from collections import Counter

with open("../../data/processed/dataset_asli.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total data (6 kelas): {len(data)}")

# Kategori yang dipertahankan
KELAS_DIPAKAI = {"banjir", "gempa", "kebakaran", "longsor"}

# Filter: hanya ambil 4 kelas dominan
data_4kelas = [d for d in data if d["label"] in KELAS_DIPAKAI]

print(f"Data 4 kelas        : {len(data_4kelas)}")
print(f"Data dibuang        : {len(data) - len(data_4kelas)}")

# Distribusi final
print("\nDistribusi final:")
labels = Counter(d["label"] for d in data_4kelas)
for label, jumlah in labels.most_common():
    bar = "█" * (jumlah // 40)
    print(f"  {label:12} {jumlah:4}  {bar}")

# Simpan
with open("../../data/processed/dataset_4kelas.json", "w", encoding="utf-8") as f:
    json.dump(data_4kelas, f, ensure_ascii=False, indent=2)

print(f"\nTersimpan: dataset_4kelas.json ({len(data_4kelas)} data)")