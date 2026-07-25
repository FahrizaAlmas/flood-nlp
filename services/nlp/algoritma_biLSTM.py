"""
algoritma_bilstm.py
===================
"""

import numpy as np
import re
import csv
import io


CONTOH_CSV = """full_text
gempa mengguncang cianjur pagi ini
banjir besar melanda jakarta selatan
kebakaran hebat di pasar tanah abang
"""


# BAGIAN 1: baca CSV, ambil kolom teksnya
def baca_csv(teks_csv):
    reader = csv.DictReader(io.StringIO(teks_csv))
    return [baris["full_text"] for baris in reader]


# BAGIAN 2: bersihin teks (buang URL, mention, hashtag, dst)
def praproses(teks):
    teks = re.sub(r"http\S+", "", teks)
    teks = re.sub(r"@\w+", "", teks)
    teks = re.sub(r"#\w+", "", teks)
    teks = re.sub(r"[^a-zA-Z\s]", "", teks)
    return teks.lower().strip()


# BAGIAN 3: kata → angka, terus disamain panjangnya
# vocab kecil doang, cuma buat demo (aslinya 5.835 kata)
VOCAB = {
    "<PAD>": 0, "<UNK>": 1,
    "gempa": 2, "mengguncang": 3, "cianjur": 4, "pagi": 5, "ini": 6,
    "banjir": 7, "besar": 8, "melanda": 9, "jakarta": 10, "selatan": 11,
    "kebakaran": 12, "hebat": 13, "di": 14, "pasar": 15, "tanah": 16, "abang": 17,
}
MAX_LEN = 10   # aslinya 100, dikecilin biar gampang dibaca

def tokenisasi_encoding(teks_bersih):
    tokens = teks_bersih.split()
    encoded = [VOCAB.get(t, VOCAB["<UNK>"]) for t in tokens]

    if len(encoded) < MAX_LEN:
        encoded += [VOCAB["<PAD>"]] * (MAX_LEN - len(encoded))
    else:
        encoded = encoded[:MAX_LEN]

    return encoded


# BAGIAN 4: angka → vektor (embedding)
EMBED_DIM = 8   # aslinya 100
np.random.seed(42)
EMBEDDING_MATRIX = np.random.randn(len(VOCAB), EMBED_DIM) * 0.1

def embed(encoded):
    return np.array([EMBEDDING_MATRIX[idx] for idx in encoded])


# BAGIAN 5: fungsi aktivasi
def sigmoid(x):
    """Peras jadi 0-1, dipakai buat GERBANG (seberapa persen)."""
    return 1 / (1 + np.exp(-x))

def tanh(x):
    """Peras jadi -1 sampai 1, dipakai buat ISI/KONTEN."""
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


# BAGIAN 6: satu sel LSTM -- ini Persamaan (2.1) sampai (2.6)
HIDDEN_DIM = 6   # aslinya 128

def inisialisasi_bobot_lstm(input_dim, hidden_dim):
    """W dan b -- di sistem asli ini hasil training, di sini acak doang."""
    gabungan_dim = input_dim + hidden_dim
    return {
        "W_f": np.random.randn(hidden_dim, gabungan_dim) * 0.1, "b_f": np.zeros(hidden_dim),
        "W_i": np.random.randn(hidden_dim, gabungan_dim) * 0.1, "b_i": np.zeros(hidden_dim),
        "W_C": np.random.randn(hidden_dim, gabungan_dim) * 0.1, "b_C": np.zeros(hidden_dim),
        "W_o": np.random.randn(hidden_dim, gabungan_dim) * 0.1, "b_o": np.zeros(hidden_dim),
    }

def sel_lstm(x_t, h_prev, C_prev, bobot):
    """Satu langkah LSTM. x_t=kata sekarang, h_prev/C_prev=dari kata sebelumnya."""
    gabungan = np.concatenate([h_prev, x_t])                      # [h_{t-1}, x_t]

    f_t = sigmoid(bobot["W_f"] @ gabungan + bobot["b_f"])          # (2.1) forget gate
    i_t = sigmoid(bobot["W_i"] @ gabungan + bobot["b_i"])          # (2.2) input gate
    C_kandidat = tanh(bobot["W_C"] @ gabungan + bobot["b_C"])      # (2.3) kandidat cell state
    C_t = f_t * C_prev + i_t * C_kandidat                           # (2.4) update cell state
    o_t = sigmoid(bobot["W_o"] @ gabungan + bobot["b_o"])          # (2.5) output gate
    h_t = o_t * tanh(C_t)                                            # (2.6) hidden state

    return h_t, C_t


# BAGIAN 7: jalanin sel_lstm buat semua kata, satu arah aja
def lstm_satu_arah(urutan_embedding, bobot, hidden_dim, arah="maju"):
    h = np.zeros(hidden_dim)
    C = np.zeros(hidden_dim)

    urutan = urutan_embedding if arah == "maju" else urutan_embedding[::-1]
    for x_t in urutan:
        h, C = sel_lstm(x_t, h, C, bobot)

    return h   # hidden state terakhir


# BAGIAN 8: Bi-LSTM -- ini Persamaan (2.7) sampai (2.9)
bobot_maju = inisialisasi_bobot_lstm(EMBED_DIM, HIDDEN_DIM)
bobot_mundur = inisialisasi_bobot_lstm(EMBED_DIM, HIDDEN_DIM)

def bilstm(urutan_embedding):
    h_maju = lstm_satu_arah(urutan_embedding, bobot_maju, HIDDEN_DIM, "maju")      # (2.7)
    h_mundur = lstm_satu_arah(urutan_embedding, bobot_mundur, HIDDEN_DIM, "mundur") # (2.8)

    h_gabungan = np.concatenate([h_maju, h_mundur])                                  # (2.9)
    # ukurannya HIDDEN_DIM*2 -- di sistem asli 128*2 = 256

    return h_gabungan


# BAGIAN 9: klasifikasi -- linear → ReLU → linear → softmax
LABEL = ["banjir", "gempa", "kebakaran", "longsor"]

W1 = np.random.randn(16, HIDDEN_DIM * 2) * 0.1   # aslinya 256 → 64
b1 = np.zeros(16)
W2 = np.random.randn(len(LABEL), 16) * 0.1        # aslinya 64 → 4
b2 = np.zeros(len(LABEL))

def klasifikasi(representasi):
    z1 = relu(W1 @ representasi + b1)
    logits = W2 @ z1 + b2
    probabilitas = softmax(logits)

    idx_terbaik = int(np.argmax(probabilitas))
    return LABEL[idx_terbaik], probabilitas[idx_terbaik] * 100


# BAGIAN 10: gabungin semua tahap jadi satu pipeline
def proses_satu_tweet(teks_mentah):
    teks_bersih = praproses(teks_mentah)
    encoded = tokenisasi_encoding(teks_bersih)
    embedding = embed(encoded)
    representasi = bilstm(embedding)
    label, confidence = klasifikasi(representasi)
    return teks_bersih, label, confidence


# BAGIAN 11: jalanin demo dari CSV sampai hasil
if __name__ == "__main__":
    print("=" * 65)
    print(" DEMO ALGORITMA BI-LSTM: DARI CSV SAMPAI PREDIKSI")
    print("=" * 65)

    daftar_tweet = baca_csv(CONTOH_CSV)
    print(f"\nTweet terbaca dari CSV: {len(daftar_tweet)}\n")

    for nomor, tweet_mentah in enumerate(daftar_tweet, start=1):
        teks_bersih, label, confidence = proses_satu_tweet(tweet_mentah)
        print(f"[{nomor}] Asli  : {tweet_mentah}")
        print(f"    Bersih: {teks_bersih}")
        print(f"    Hasil : {label.upper()} ({confidence:.1f}%)")
        print("-" * 65)

    print("\nCatatan: bobot di sini acak (belum training), jadi hasil")
    print("di atas cuma buat nunjukin ALURNYA, bukan akurasi beneran.")