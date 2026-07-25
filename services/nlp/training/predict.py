"""

Alat uji manual model Bi-LSTM.
Masukkan teks tweet baru trus model tebak jenis bencananya.
"""

import torch
import torch.nn.functional as F
import re

from bilstm_model import BencanaBiLSTM
from bilstm_dataset import ID_TO_LABEL


# ----- Fungsi cleaning, sama dengan preprocessing -----
def bersihkan_teks(teks):
    teks = re.sub(r"http\S+|www\S+", "", str(teks))
    teks = re.sub(r"@\w+", "", teks)
    teks = re.sub(r"#\w+", "", teks)
    teks = re.sub(r"[^\w\s]", " ", teks)
    teks = re.sub(r"\d+", "", teks)
    teks = teks.lower()
    teks = " ".join(teks.split())
    return teks


# ----- Load model yang sudah dilatih -----
print("Memuat model...")
checkpoint = torch.load("model_terbaik.pt")
vocab  = checkpoint["vocab"]
config = checkpoint["config"]

model = BencanaBiLSTM(
    vocab_size=config["vocab_size"],
    embed_dim=config["embed_dim"],
    hidden_dim=config["hidden_dim"],
    num_classes=config["num_classes"],
    num_layers=config["num_layers"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("Model siap.\n")


# ----- Fungsi prediksi -----
def prediksi_bencana(teks):
    """Prediksi jenis bencana dari satu teks tweet."""
    # Bersihkan
    teks_bersih = bersihkan_teks(teks)

    # Encode ke ID angka
    kata_kata = teks_bersih.split()
    encoded = [vocab.get(kata, 1) for kata in kata_kata]

    # Padding ke max_length
    max_len = config["max_length"]
    if len(encoded) < max_len:
        encoded = encoded + [0] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]

    # Ubah ke tensor (tambah dimensi batch)
    tensor = torch.tensor([encoded], dtype=torch.long)

    # Prediksi
    with torch.no_grad():
        output = model(tensor)
        # Softmax mengubah skor jadi probabilitas (0-1)
        probabilitas = F.softmax(output, dim=1)
        keyakinan, prediksi = torch.max(probabilitas, dim=1)

    label = ID_TO_LABEL[prediksi.item()]
    confidence = keyakinan.item() * 100

    return label, confidence, probabilitas[0]


# ----- Mode interaktif -----
print("="*55)
print("UJI MODEL DETEKSI BENCANA")
print("Ketik tweet, model akan menebak jenis bencananya.")
print("Ketik 'keluar' untuk berhenti.")
print("="*55)

while True:
    teks = input("\nMasukkan tweet: ")
    if teks.lower() in ["keluar", "exit", "quit"]:
        print("Selesai.")
        break

    if not teks.strip():
        continue

    label, confidence, semua_prob = prediksi_bencana(teks)

    print(f"\n  Prediksi  : {label.upper()}")
    print(f"  Keyakinan : {confidence:.1f}%")

    # Tampilkan probabilitas semua kategori
    print(f"  Detail:")
    for i, prob in enumerate(semua_prob):
        nama = ID_TO_LABEL[i]
        bar = "█" * int(prob.item() * 30)
        print(f"    {nama:15} {prob.item()*100:5.1f}% {bar}")