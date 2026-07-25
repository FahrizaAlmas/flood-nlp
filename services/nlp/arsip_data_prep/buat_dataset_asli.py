"""
buat_dataset_asli.py
====================
Membuat dataset versi BERSIH tanpa data augmentasi.
Input  : dataset_final.json (campuran asli + augmentasi)
Output : dataset_asli.json (hanya data asli)

Alasan: augmentasi acak-kata merusak struktur kalimat sehingga
model belajar pola yang salah (semua kalimat aneh → tsunami).
Kita kembali ke data asli saja untuk model yang lebih jujur.
"""

import json
from collections import Counter

with open("../../data/processed/dataset_final.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total data (campuran): {len(data)}")

# Ambil HANYA data asli (buang semua augmentasi)
data_asli = [d for d in data if not d.get("augmented", False)]

print(f"Data asli           : {len(data_asli)}")
print(f"Augmentasi dibuang  : {len(data) - len(data_asli)}")

# Distribusi setelah buang augmentasi
print("\nDistribusi data asli per kategori:")
labels = Counter(d["label"] for d in data_asli)
for label, jumlah in labels.most_common():
    bar = "█" * (jumlah // 40)
    status = "✓" if jumlah >= 200 else "⚠ KURANG"
    print(f"  {label:20} {jumlah:4}  {bar} {status}")

# Simpan
with open("../../data/processed/dataset_asli.json", "w", encoding="utf-8") as f:
    json.dump(data_asli, f, ensure_ascii=False, indent=2)

print(f"\nTersimpan: data/processed/dataset_asli.json ({len(data_asli)} data)")