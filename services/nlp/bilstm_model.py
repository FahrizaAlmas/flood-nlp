"""
bilstm_model.py
===============

Alura
Tweet → Embedding → Bi-LSTM → Klasifikasi → keluar prediksi bencana

"""

import torch
import torch.nn as nn


class BencanaBiLSTM(nn.Module):
    """
    Model buat klasifikasi 4 jenis bencana:
    banjir, gempa, kebakaran, longsor
    """

    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128,
                 num_classes=4, num_layers=2, dropout=0.3):
  
        super().__init__()

        # ========================================================
        # LAYER 1: EMBEDDING
        # Ini yang ngubah tiap ID kata jadi vektor 100 angka,
        # semacam "representasi makna" dari kata itu.
        # padding_idx=0 → khusus buat PAD, vektornya nol terus,
        # gak ikut dilatih (soalnya emang cuma pengisi doang)
        # ========================================================
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        # ========================================================
        # LAYER 2: BI-LSTM
        # Bagian inti -- baca kalimat dari KIRI KE KANAN dan
        # KANAN KE KIRI bareng-bareng, terus digabung jadi satu.
        #
        # bidirectional=True → ini yang bikin dia jadi "Bi"-LSTM
        # batch_first=True   → biar formatnya [batch, panjang, fitur]
        # ========================================================
        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # ========================================================
        # LAYER 3: KLASIFIKASI HEAD
        # Ubah hasil Bi-LSTM jadi skor buat 4 kategori bencana.
        #
        # hidden_dim * 2 soalnya Bi-LSTM ada 2 arah (maju + mundur)
        # yang nanti ditempel jadi satu representasi
        # ========================================================
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # ----- STEP 1: Embedding -----
        # [32, 100] → [32, 100, 100]
        # (batch, panjang_tweet) → (batch, panjang_tweet, embed_dim)
        embedded = self.embedding(x)

        # ----- STEP 2: Bi-LSTM -----
        # lstm_out itu output tiap kata 
        # h_n itu "kesimpulan akhir" dari seluruh kalimat
        lstm_out, (h_n, c_n) = self.bilstm(embedded)

        # h_n bentuknya: [num_layers * 2, batch, hidden_dim]
        # dikali 2 karena bidirectional (arah maju + mundur)
        # kita ambil cuma layer PALING TERAKHIR, dua arahnya

        # ambil hidden state arah maju, dari layer terakhir
        forward_hidden = h_n[-2, :, :]   # bentuk: [batch, hidden_dim]
        # ambil hidden state arah mundur, dari layer terakhir
        backward_hidden = h_n[-1, :, :]  # bentuk: [batch, hidden_dim]

        # gabung dua-duanya jadi satu representasi kalimat utuh
        # bentuk: [batch, hidden_dim * 2]
        kalimat_representasi = torch.cat(
            (forward_hidden, backward_hidden), dim=1
        )

        # ----- STEP 3: Klasifikasi -----
        out = self.dropout(kalimat_representasi)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)  # bentuk: [batch, num_classes]

        return logits



# TES CEPAT: coba bangun modelnya, liat jalan apa engga

if __name__ == "__main__":

    # parameter yang dipake sesuai dataset kita
    VOCAB_SIZE  = 5835  # dari bilstm_dataset.py
    NUM_CLASSES = 4      # banjir, gempa, kebakaran, longsor

    print("Lagi bangun model Bi-LSTM...")
    model = BencanaBiLSTM(
        vocab_size=VOCAB_SIZE,
        embed_dim=100,
        hidden_dim=128,
        num_classes=NUM_CLASSES,
        num_layers=2,
        dropout=0.3
    )

    print(model)

    # itung total parameter yang bakal dilatih
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameter: {total_params:,}")

    # ----- coba pake data ngasal dulu -----
    print("\nTes forward pass pake data dummy...")
    batch_size = 32
    seq_length = 100

    # bikin data ngasal: 32 tweet, tiap tweet 100 angka acak
    dummy_input = torch.randint(0, VOCAB_SIZE, (batch_size, seq_length))
    print(f"Input shape : {dummy_input.shape}")

    # jalanin forward pass-nya
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"(Artinya: {batch_size} tweet, masing-masing dapet 4 skor kategori)")

    print("\nModel berhasil dibangun, jalan tanpa error.")