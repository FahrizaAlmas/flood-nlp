"""
evaluate.py
===========
Evaluasi mendalam model Bi-LSTM yang sudah dilatih.
Ga cukup hanya akurasi total. perlu lihat performa
per kategori bencana untuk menemukan kelemahan model.

Menghasilkan:
1. Classification report (precision, recall, f1 per kelas)
2. Confusion matrix (di mana model salah tebak)
3. Analisis khusus data asli vs augmentasi
"""

import json
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from bilstm_dataset import BencanaDataset, bangun_vocab, split_data_no_leak, LABEL_MAP, ID_TO_LABEL
from bilstm_model import BencanaBiLSTM


def main():
    # Load data dan model tersimpan 
    print("Memuat data dan model...")
    with open("../../data/processed/dataset_4kelas.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    checkpoint = torch.load("model_terbaik.pt")
    vocab     = checkpoint["vocab"]
    config    = checkpoint["config"]

    # Pakai split yang SAMA dengan training (seed sama)
    print("Membagi data (tanpa leakage)...")
    data_train, data_test = split_data_no_leak(data)

    dataset_test = BencanaDataset(data_test, vocab, max_length=config["max_length"])
    loader_test  = DataLoader(dataset_test, batch_size=32, shuffle=False)

    # Bangun ulang model dan load bobot
    device = torch.device("cpu")
    model = BencanaBiLSTM(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_classes=config["num_classes"],
        num_layers=config["num_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # ----- Kumpulkan semua prediksi -----
    semua_prediksi = []
    semua_label    = []

    with torch.no_grad():
        for teks, label in loader_test:
            output   = model(teks)
            prediksi = torch.argmax(output, dim=1)
            semua_prediksi.extend(prediksi.tolist())
            semua_label.extend(label.tolist())

    # ----- Classification Report -----
    # precision: dari semua yang ditebak "X", berapa yang benar X
    # recall   : dari semua X yang asli, berapa yang berhasil ditebak
    # f1-score : gabungan precision dan recall
    nama_label = [ID_TO_LABEL[i] for i in range(len(LABEL_MAP))]

    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(
        semua_label, semua_prediksi,
        target_names=nama_label,
        digits=3,
        zero_division=0
    ))

    # ----- Confusion Matrix -----
    print("="*60)
    print("CONFUSION MATRIX")
    print("(baris = label asli, kolom = prediksi model)")
    print("="*60)

    cm = confusion_matrix(semua_label, semua_prediksi)

    # Header
    print(f"\n{'':15}", end="")
    for nama in nama_label:
        print(f"{nama[:6]:>8}", end="")
    print()

    # Isi matrix
    for i, baris in enumerate(cm):
        print(f"{nama_label[i]:15}", end="")
        for nilai in baris:
            print(f"{nilai:>8}", end="")
        print()

    # Analisis data asli vs augmentasi di test set 
    print("\n" + "="*60)
    print("ANALISIS DATA ASLI vs AUGMENTASI (di test set)")
    print("="*60)
    asli = sum(1 for d in data_test if not d.get("augmented", False))
    aug  = len(data_test) - asli
    print(f"Data asli di test set      : {asli}")
    print(f"Data augmentasi di test set: {aug}")
    if aug > 0:
        print("\n⚠ PERHATIAN: ada data augmentasi di test set.")
        print("  Ini bisa membuat akurasi terlihat lebih tinggi dari sebenarnya.")
        print("  Untuk evaluasi jujur, idealnya test set hanya data asli.")


if __name__ == "__main__":
    main()