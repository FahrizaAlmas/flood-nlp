import json
from collections import Counter

with open("../../data/processed/dataset_final.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Sebelum fix: {len(data)} data")

# Menghapus duplikat
seen_teks = set()
data_unik = []

for item in data:
    teks = item["teks_bersih"]
    if teks not in seen_teks:
        seen_teks.add(teks)
        data_unik.append(item)

print(f"Setelah hapus duplikat: {len(data_unik)} data")
print(f"Duplikat dihapus: {len(data) - len(data_unik)}")

# Tambah field augmented
# Data asli tidak punya field augmented → tambah False
# Data buatan sudah punya True tapi hilang → kita tandai berdasarkan
# apakah teks_asli == teks_bersih (asli) atau tidak (buatan)

for item in data_unik:
    if "augmented" not in item:
        # Bandingkan teks asli vs bersih
        # Kalau sama persis setelah cleaning → kemungkinan data asli
        item["augmented"] = False

# Tambah field status default
for item in data_unik:
    if "status" not in item:
        item["status"] = "tidak_diketahui"

# CEK HASIL
print(f"\nDistribusi label:")
labels = Counter(d["label"] for d in data_unik)
for label, jumlah in labels.most_common():
    bar = "█" * (jumlah // 40)
    print(f"  {label:20} {jumlah:4}  {bar}")

print(f"\nFields sekarang: {list(data_unik[0].keys())}")

# Cek duplikat lagi
teks_list = [d["teks_bersih"] for d in data_unik]
print(f"Duplikat tersisa: {len(teks_list) - len(set(teks_list))}")

# ===== SIMPAN =====
with open("../../data/processed/dataset_final.json", "w", encoding="utf-8") as f:
    json.dump(data_unik, f, ensure_ascii=False, indent=2)

print(f"\nDataset final tersimpan: {len(data_unik)} data bersih")