import torch

# ===== BAGIAN 1: Membuat Tensor =====

# Satu angka
a = torch.tensor(5.0)
print("Satu angka:", a)

# Deretan angka - bayangkan ini representasi 1 tweet
# Setiap angka mewakili 1 kata
tweet_satu = torch.tensor([23.0, 145.0, 67.0, 89.0])
print("Satu tweet:", tweet_satu)

# Beberapa tweet sekaligus - ini yang masuk ke model nanti
# 3 tweet, masing-masing 4 kata
batch_tweet = torch.tensor([
    [23.0, 145.0,  67.0, 89.0],
    [12.0,  34.0,  90.0, 11.0],
    [55.0,  78.0, 100.0, 45.0],
])
print("Beberapa tweet:", batch_tweet)
print("Ukurannya:", batch_tweet.shape)

# ===== BAGIAN 2: Shape =====

print("\n--- Shape ---")
print("Shape tweet tunggal:", tweet_satu.shape)
print("Shape batch tweet:", batch_tweet.shape)

# ===== BAGIAN 3: Operasi dasar =====

print("\n--- Operasi ---")
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print("Penjumlahan:", x + y)
print("Perkalian:", x * y)
print("Rata-rata:", x.mean())