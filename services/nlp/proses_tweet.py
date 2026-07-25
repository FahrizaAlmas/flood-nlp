"""
proses_tweet.py
===============
Gabungan model klasifikasi + ekstraksi lokasi.
Satu tweet masuk, keluar: jenis bencana + lokasi + koordinat.
"""

import torch
import torch.nn.functional as F
import re

from bilstm_model import BencanaBiLSTM
from bilstm_dataset import ID_TO_LABEL
from ekstrak_lokasi import load_gazetteer, ekstrak_lokasi


# fungsi bersihin teks, sama kayak pas preprocessing
def bersihkan_teks(teks):
    teks = re.sub(r"http\S+|www\S+", "", str(teks))
    teks = re.sub(r"@\w+", "", teks)
    teks = re.sub(r"#\w+", "", teks)
    teks = re.sub(r"[^\w\s]", " ", teks)
    teks = re.sub(r"\d+", "", teks)
    teks = teks.lower()
    teks = " ".join(teks.split())
    return teks


# load model yang udah kita latih tadi
print("Loading model sama gazetteer...")
checkpoint = torch.load("model_terbaik.pt")
vocab   = checkpoint["vocab"]
config  = checkpoint["config"]

model = BencanaBiLSTM(
    vocab_size=config["vocab_size"],
    embed_dim=config["embed_dim"],
    hidden_dim=config["hidden_dim"],
    num_classes=config["num_classes"],
    num_layers=config["num_layers"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# load daftar wilayah buat cari lokasi
gazetteer = load_gazetteer()
print(f"Model siap. Gazetteer: {len(gazetteer)} wilayah.\n")


# ini fungsi utama. nerima tweet mentah
def proses_tweet(teks_asli):
    # bersihin dulu buat dikasih ke model
    teks_bersih = bersihkan_teks(teks_asli)

    # kalo kepanjangan atau kependekan, tetep proses aja
    kata_kata = teks_bersih.split()
    encoded = [vocab.get(k, 1) for k in kata_kata]

    max_len = config["max_length"]
    if len(encoded) < max_len:
        encoded = encoded + [0] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]

    tensor = torch.tensor([encoded], dtype=torch.long)

    # prediksi jenis bencananya
    with torch.no_grad():
        output = model(tensor)
        prob = F.softmax(output, dim=1)
        keyakinan, prediksi = torch.max(prob, dim=1)

    bencana = ID_TO_LABEL[prediksi.item()]
    confidence = keyakinan.item()

    # cari lokasinya pake teks asli (biar nama kota ga keburu ilang)
    lokasi = ekstrak_lokasi(teks_asli, gazetteer)

    # rangkum jadi satu hasil
    return {
        "teks":       teks_asli,
        "bencana":    bencana,
        "confidence": round(confidence * 100, 1),
        "lokasi":     lokasi,
    }


# ===== TEST =====
if __name__ == "__main__":
    tweet_uji = [
        "banjir parah melanda kota medan warga mengungsi",
        "gempa mengguncang cianjur terasa sampai bandung",
        "kebakaran hutan di kalimantan barat semakin meluas",
        "longsor tutup akses jalan di bogor",
        "banjir bandang di palu sulawesi tengah korban berjatuhan",
        "hujan deras seharian bikin macet",
    ]

    print("="*60)
    print("HASIL PROSES TWEET")
    print("="*60)

    for tweet in tweet_uji:
        hasil = proses_tweet(tweet)
        print(f"\nTweet   : {hasil['teks']}")
        print(f"Bencana : {hasil['bencana'].upper()} ({hasil['confidence']}%)")
        if hasil["lokasi"]:
            for lok in hasil["lokasi"]:
                print(f"Lokasi  : {lok['nama']} ({lok['lat']:.4f}, {lok['lon']:.4f})")
        else:
            print(f"Lokasi  : (tidak terdeteksi)")