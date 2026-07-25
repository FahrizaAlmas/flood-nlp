"""
train.py
========
Script training model Bi-LSTM untuk klasifikasi bencana alam.

Alur:
1. Load dataset dan model
2. Loop training: model belajar dari data, perbaiki diri sendiri
3. Evaluasi: cek seberapa pintar model di data yang belum pernah dilihat
4. Simpan model terbaik
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time

from bilstm_dataset import BencanaDataset, bangun_vocab, split_data_no_leak, LABEL_MAP, ID_TO_LABEL
from bilstm_model import BencanaBiLSTM


# ============================================================
# KONFIGURASI
# Semua angka penting dikumpulkan di sini biar gampang diubah
# ============================================================

EMBED_DIM    = 100
HIDDEN_DIM   = 128
NUM_LAYERS   = 2
DROPOUT      = 0.3
BATCH_SIZE   = 32
MAX_LENGTH   = 100
LEARNING_RATE = 0.001
NUM_EPOCHS   = 15


def main():
    # ========================================================
    # LANGKAH 1: SIAPKAN DATA
    # ========================================================
    print("Membaca dataset...")
    with open("../../data/processed/dataset_4kelas.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab = bangun_vocab(data, min_frekuensi=2)
    print(f"Vocabulary: {len(vocab)} kata")

    print("Membagi data (tanpa leakage)...")
    data_train, data_test = split_data_no_leak(data)
    print(f"Training: {len(data_train)} | Testing: {len(data_test)}")

    dataset_train = BencanaDataset(data_train, vocab, max_length=MAX_LENGTH)
    dataset_test  = BencanaDataset(data_test,  vocab, max_length=MAX_LENGTH)

    loader_train = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True)
    loader_test  = DataLoader(dataset_test,  batch_size=BATCH_SIZE, shuffle=False)


    # LANGKAH 2: SIAPKAN MODEL

    device = torch.device("cpu")  # pake CPU kita intel corei5 7th Gen.
    print(f"\nDevice: {device}")

    model = BencanaBiLSTM(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=len(LABEL_MAP),
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)


    # LANGKAH 3: SIAPKAN LOSS FUNCTION DAN OPTIMIZER
    #
    # CrossEntropyLoss : mengukur seberapa salah prediksi model cocok untuk klasifikasi banyak kategori
    # Adam optimizer   : "guru" yang memperbaiki bobot model berdasarkan kesalahan yang dihitung loss
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


    # LANGKAH 4: FUNGSI EVALUASI
    # Mengukur akurasi model di data testing
    # (data yang TIDAK pernah dilihat saat training)

    def evaluasi(loader):
        model.eval()  # mode evaluasi (matikan dropout)
        benar = 0
        total = 0
        total_loss = 0

        with torch.no_grad():  # tidak perlu hitung gradient saat evaluasi
            for teks, label in loader:
                teks, label = teks.to(device), label.to(device)
                output = model(teks)
                loss = criterion(output, label)
                total_loss += loss.item()

                prediksi = torch.argmax(output, dim=1)
                benar += (prediksi == label).sum().item()
                total += label.size(0)

        akurasi = benar / total * 100
        avg_loss = total_loss / len(loader)
        return akurasi, avg_loss

    # LANGKAH 5: TRAINING LOOP (Bismillah bener!!!)
    # Loop utama: model belajar dari data sebanyak NUM_EPOCHS kali
    
    print(f"\n{'='*60}")
    print("MULAI TRAINING")
    print(f"{'='*60}\n")

    best_akurasi = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()  # mode training (aktifkan dropout)
        waktu_mulai = time.time()

        total_loss = 0
        benar_train = 0
        total_train = 0

        for teks, label in loader_train:
            teks, label = teks.to(device), label.to(device)

            # ----- Forward pass!!!
            optimizer.zero_grad()      # reset gradient dari batch sebelumnya
            output = model(teks)        # model menebak
            loss = criterion(output, label)  # hitung kesalahan

            # ----- Backward pass!!!
            loss.backward()             # hitung gradient (arah perbaikan)
            optimizer.step()            # perbaiki bobot model

            total_loss += loss.item()

            prediksi = torch.argmax(output, dim=1)
            benar_train += (prediksi == label).sum().item()
            total_train += label.size(0)

        # Hitung statistik epoch ini
        train_loss = total_loss / len(loader_train)
        train_acc  = benar_train / total_train * 100

        # Evaluasi di data testing
        test_acc, test_loss = evaluasi(loader_test)

        waktu_epoch = time.time() - waktu_mulai

        print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:5.2f}% | "
              f"Waktu: {waktu_epoch:.1f}s")

        # Simpan model kalau ini yang terbaik so far...
        if test_acc > best_akurasi:
            best_akurasi = test_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "label_map": LABEL_MAP,
                "config": {
                    "vocab_size":  len(vocab),
                    "embed_dim":   EMBED_DIM,
                    "hidden_dim":  HIDDEN_DIM,
                    "num_layers":  NUM_LAYERS,
                    "num_classes": len(LABEL_MAP),
                    "max_length":  MAX_LENGTH,
                }
            }, "model_terbaik.pt")
            print(f"         → Model disimpan (akurasi terbaik: {test_acc:.2f}%)")

    print(f"\n{'='*60}")
    print(f"TRAINING SELESAI")
    print(f"Akurasi terbaik: {best_akurasi:.2f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()