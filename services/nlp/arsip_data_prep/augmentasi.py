import json
import random

# Baca data bersih
with open("../../data/processed/dataset_gabungan.json", "r", encoding="utf-8") as f:
    data = json.load(f)


# Augmentasi

def acak_urutan_kata(teks):
    """Acak posisi beberapa kata di tengah kalimat"""
    kata = teks.split()
    if len(kata) <= 3:
        return teks
    # Acak kata di posisi tengah, pertahankan kata pertama & terakhir
    tengah = kata[1:-1]
    random.shuffle(tengah)
    return " ".join([kata[0]] + tengah + [kata[-1]])


def hapus_kata_acak(teks):
    """Hapus satu kata acak yang tidak penting"""
    kata_tidak_penting = {"di", "ke", "dari", "yang", "dan", 
                           "atau", "ini", "itu", "juga", "sudah"}
    kata = teks.split()
    if len(kata) <= 3:
        return teks
    # Cari kata yang bisa dihapus
    kandidat = [i for i, k in enumerate(kata) if k in kata_tidak_penting]
    if kandidat:
        hapus_idx = random.choice(kandidat)
        kata.pop(hapus_idx)
    return " ".join(kata)


def duplikasi_dengan_variasi(teks):
    """Pilih salah satu teknik augmentasi secara acak"""
    teknik = random.choice([acak_urutan_kata, hapus_kata_acak])
    return teknik(teks)


# ===== PROSES AUGMENTASI =====

# Target jumlah data per kategori
TARGET = 500

# Hitung data per label sekarang
from collections import Counter
distribusi = Counter(d["label"] for d in data)

print("Sebelum augmentasi:")
for label, jumlah in distribusi.most_common():
    print(f"  {label:20} {jumlah}")

# Pisahkan data per label
data_per_label = {}
for item in data:
    label = item["label"]
    if label not in data_per_label:
        data_per_label[label] = []
    data_per_label[label].append(item)

# Augmentasi label yang kurang dari TARGET
data_augmented = list(data)  # mulai dari data asli

for label, items in data_per_label.items():
    jumlah_sekarang = len(items)

    if jumlah_sekarang >= TARGET:
        continue  # sudah cukup, skip

    jumlah_kurang = TARGET - jumlah_sekarang
    print(f"\nAugmentasi '{label}': perlu tambah {jumlah_kurang} data")

    for i in range(jumlah_kurang):
        # Pilih data asli secara acak
        item_asli = random.choice(items)
        teks_baru = duplikasi_dengan_variasi(item_asli["teks_bersih"])

        data_augmented.append({
            "teks_asli":   item_asli["teks_asli"],
            "teks_bersih": teks_baru,
            "label":       label,
            "augmented":   True  # tandai ini data augmentasi
        })

# ===== HASIL =====

distribusi_baru = Counter(d["label"] for d in data_augmented)

print("\n\nSetelah augmentasi:")
for label, jumlah in distribusi_baru.most_common():
    bar = "█" * (jumlah // 40)
    print(f"  {label:20} {jumlah:4}  {bar}")

print(f"\nTotal data: {len(data)} → {len(data_augmented)}")

# Simpan
with open("../../data/processed/dataset_final.json", "w", encoding="utf-8") as f:
    json.dump(data_augmented, f, ensure_ascii=False, indent=2)

print("Tersimpan di data/processed/dataset_final.json")