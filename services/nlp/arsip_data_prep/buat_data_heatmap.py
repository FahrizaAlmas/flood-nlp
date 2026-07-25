"""
buat_data_heatmap.py
====================
Proses semua tweet di dataset, ambil yang ada lokasinya,
simpan jadi data koordinat buat heatmap.
"""

import json
from collections import Counter
from proses_tweet import proses_tweet
import random
random.seed(42)


# ambil dataset yang udah bersih (4 kelas)
print("Baca dataset...")
with open("../../data/processed/dataset_4kelas.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total tweet: {len(data)}")
print("Lagi proses semua tweet, sabar ya...\n")

titik_heatmap = []
ada_lokasi = 0

# proses satu-satu
for i, item in enumerate(data):
    # pake teks asli biar nama kota ga keburu keapus pas cleaning
    teks = item.get("teks_asli", item["teks_bersih"])
    hasil = proses_tweet(teks)

    # cuma simpen yang kedeteksi lokasinya
    if hasil["lokasi"]:
        ada_lokasi += 1
        for lok in hasil["lokasi"]:
            # kasih sebaran acak dikit di sekitar kota
            # biar titiknya ga numpuk di satu spot persis
            # 0.05 derajat itu kira-kira 5 km, cukup buat nyebar natural
            jitter_lat = random.uniform(-0.05, 0.05)
            jitter_lon = random.uniform(-0.05, 0.05)
            titik_heatmap.append({
                "bencana": hasil["bencana"],
                "lokasi":  lok["nama"],
                "lat":     lok["lat"] + jitter_lat,
                "lon":     lok["lon"] + jitter_lon,
            })

    # kasih tau progress tiap 500 tweet
    if (i + 1) % 500 == 0:
        print(f"  udah proses {i+1}/{len(data)} tweet...")

print(f"\nSelesai!")
print(f"Tweet yang ada lokasinya : {ada_lokasi} dari {len(data)}")
print(f"Total titik heatmap      : {len(titik_heatmap)}")

# liat sebaran bencananya
print("\nSebaran bencana di titik heatmap:")
c = Counter(t["bencana"] for t in titik_heatmap)
for bencana, jumlah in c.most_common():
    print(f"  {bencana:12} {jumlah}")

# simpen buat dipake heatmap nanti
with open("../../data/processed/data_heatmap.json", "w", encoding="utf-8") as f:
    json.dump(titik_heatmap, f, ensure_ascii=False, indent=2)

print(f"\nTersimpan: data_heatmap.json")