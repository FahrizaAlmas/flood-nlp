"""
bilstm_dataset.py
=================
PyTorch Dataset buat data tweet bencana Indonesia.
Ubah teks jadi tensor angka yang siap masuk ke Bi-LSTM.
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter


# label bencana → angka (komputer gak bisa baca kata, harus angka)
LABEL_MAP = {
    "banjir":    0,
    "gempa":     1,
    "kebakaran": 2,
    "longsor":   3,
}

# kebalikannya, angka → label (buat baca hasil prediksi)
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


def bangun_vocab(data, min_frekuensi=2):
    """
    Scan semua tweet, kumpulin kata unik, kasih ID masing-masing.
    min_frekuensi: kata yang muncul kurang dari ini diabaikan (jadi UNK)
    -- biasanya cuma typo/noise, gak berguna buat model.
    """
    semua_kata = []
    for item in data:
        semua_kata.extend(item["teks_bersih"].split())

    frekuensi = Counter(semua_kata)

    vocab = {
        "<PAD>": 0,  # pengisi kalimat pendek
        "<UNK>": 1,  # kata gak dikenal
    }

    for kata, freq in frekuensi.items():
        if freq >= min_frekuensi:
            vocab[kata] = len(vocab)

    return vocab


class BencanaDataset(Dataset):
    """Dataset tweet bencana. Ngikutin aturan PyTorch: wajib
    punya __len__ dan __getitem__."""

    def __init__(self, data, vocab, max_length=100):
        self.data = data              # list data dari JSON
        self.vocab = vocab            # kamus kata → ID
        self.max_length = max_length  # panjang tweet dipatokin segini

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """Dipanggil otomatis sama DataLoader pas training."""
        item = self.data[idx]
        teks = item["teks_bersih"]
        label = item["label"]

        encoded = self.encode(teks)
        padded = self.pad(encoded)

        teks_tensor = torch.tensor(padded, dtype=torch.long)
        label_tensor = torch.tensor(LABEL_MAP[label], dtype=torch.long)

        return teks_tensor, label_tensor

    def encode(self, teks):
        """Kata → ID angka. Kalau gak ada di vocab, jadi UNK (1)."""
        return [self.vocab.get(k, 1) for k in teks.split()]

    def pad(self, encoded):
        """Samain panjang semua kalimat ke max_length."""
        if len(encoded) < self.max_length:
            encoded = encoded + [0] * (self.max_length - len(encoded))
        else:
            encoded = encoded[:self.max_length]
        return encoded


def split_data(data, rasio_train=0.8, seed=42):
    """Bagi data jadi training (80%) & testing (20%).
    seed=42 biar pembagiannya konsisten tiap dijalanin."""
    import random
    random.seed(seed)

    data_acak = data.copy()
    random.shuffle(data_acak)

    titik_potong = int(len(data_acak) * rasio_train)
    return data_acak[:titik_potong], data_acak[titik_potong:]


def split_data_no_leak(data, rasio_train=0.8, seed=42):
    """
    Versi aman dari data leakage: data augmentasi SELALU masuk
    training, gak pernah nyampe ke test set. Jadi test set 100%
    data asli yang model belum pernah liat sama sekali.
    """
    import random
    random.seed(seed)

    data_asli = [d for d in data if not d.get("augmented", False)]
    data_aug = [d for d in data if d.get("augmented", False)]

    print(f"  Data asli      : {len(data_asli)}")
    print(f"  Data augmentasi: {len(data_aug)}")

    random.shuffle(data_asli)
    titik_potong = int(len(data_asli) * rasio_train)

    asli_train = data_asli[:titik_potong]
    asli_test = data_asli[titik_potong:]

    data_train = asli_train + data_aug   # asli 80% + semua augmentasi
    data_test = asli_test                 # cuma asli 20%

    random.shuffle(data_train)
    return data_train, data_test


# TES cepat
if __name__ == "__main__":

    print("Baca dataset...")
    with open("../../data/processed/dataset_4kelas.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Total data: {len(data)}")

    print("\nBangun vocabulary...")
    vocab = bangun_vocab(data, min_frekuensi=2)
    print(f"Ukuran vocab: {len(vocab)} kata unik")
    print(f"Contoh: banjir={vocab.get('banjir')}, gempa={vocab.get('gempa')}, "
          f"longsor={vocab.get('longsor')}")

    print("\nBagi data train/test (no-leak, karena dataset ini udah data asli semua)...")
    data_train, data_test = split_data_no_leak(data)
    print(f"Training: {len(data_train)} ({len(data_train)/len(data)*100:.0f}%)")
    print(f"Testing : {len(data_test)} ({len(data_test)/len(data)*100:.0f}%)")

    dataset_train = BencanaDataset(data_train, vocab, max_length=100)
    dataset_test = BencanaDataset(data_test, vocab, max_length=100)

    # batch_size=32: ambil 32 tweet sekaligus per iterasi
    # shuffle=True : acak urutan tiap epoch (biar gak hafal urutan)
    loader_train = DataLoader(dataset_train, batch_size=32, shuffle=True)
    loader_test = DataLoader(dataset_test, batch_size=32, shuffle=False)

    print("\nCek satu batch:")
    teks_batch, label_batch = next(iter(loader_train))
    print(f"Shape teks  : {teks_batch.shape}")
    print(f"Shape label : {label_batch.shape}")
    print(f"Contoh teks[0] : {teks_batch[0][:10]}...")
    print(f"Contoh label[0]: {label_batch[0]} = '{ID_TO_LABEL[label_batch[0].item()]}'")

    print("\nDataset siap dipakai training.")