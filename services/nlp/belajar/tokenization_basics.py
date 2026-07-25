import torch

# ===== TAHAP 1: Tokenisasi =====
# Memecah kalimat jadi daftar kata

tweet = "banjir di jakarta sudah parah tolong kirim bantuan"
tokens = tweet.split()  # pecah berdasarkan spasi
print("Tokens:", tokens)
print("Jumlah token:", len(tokens))


# ===== TAHAP 2: Buat Vocabulary =====
# Setiap kata unik dapat nomor ID

kalimat_kalimat = [
    "banjir di jakarta sudah parah",
    "gempa guncang cianjur pagi ini",
    "longsor di puncak akses jalan tertutup",
    "banjir bandang terjang sulawesi korban jiwa",
    "tolong kirim bantuan warga terdampak banjir",
]

# Kumpulkan semua kata unik
semua_kata = []
for kalimat in kalimat_kalimat:
    for kata in kalimat.split():
        if kata not in semua_kata:
            semua_kata.append(kata)

# Buat vocabulary: kata → angka
# 0 kita pakai untuk padding nanti
vocab = {"<PAD>": 0, "<UNK>": 1}  # UNK = kata yang tidak dikenal
for i, kata in enumerate(semua_kata):
    vocab[kata] = i + 2  # mulai dari angka 2

print("\nVocabulary:")
for kata, idx in vocab.items():
    print(f"  '{kata}' → {idx}")


# ===== TAHAP 3: Encoding =====
# Ubah kalimat jadi deretan angka

def encode(kalimat, vocab):
    tokens = kalimat.split()
    # Kalau kata tidak ada di vocab, pakai angka 1 (UNK)
    return [vocab.get(kata, 1) for kata in tokens]

contoh = "banjir di jakarta parah"
hasil_encode = encode(contoh, vocab)
print("\nContoh encoding:")
print(f"  '{contoh}'")
print(f"  → {hasil_encode}")

# Kata yang tidak ada di vocab
contoh_baru = "tsunami menerjang pantai barat"
hasil_encode2 = encode(contoh_baru, vocab)
print(f"\n  '{contoh_baru}'")
print(f"  → {hasil_encode2}")
print(f"  (angka 1 = kata tidak dikenal)")


# ===== TAHAP 4: Padding =====
# Semua kalimat harus panjang sama supaya bisa diproses sekaligus
# Kalimat pendek ditambah angka 0 di belakang

def pad_sequence(encoded, max_length):
    if len(encoded) < max_length:
        # Tambah 0 di belakang sampai panjangnya max_length
        encoded = encoded + [0] * (max_length - len(encoded))
    else:
        # Potong kalau terlalu panjang
        encoded = encoded[:max_length]
    return encoded

max_len = 10
kalimat_test = [
    "banjir di jakarta",           # pendek
    "gempa guncang cianjur pagi ini",  # sedang
    "longsor di puncak akses jalan tertutup korban",  # panjang
]

print("\nSetelah padding (max_length=10):")
for k in kalimat_test:
    enc = encode(k, vocab)
    padded = pad_sequence(enc, max_len)
    tensor = torch.tensor(padded)
    print(f"  '{k[:30]}...' → {tensor}")

print("\nSemua panjangnya sama:", max_len)