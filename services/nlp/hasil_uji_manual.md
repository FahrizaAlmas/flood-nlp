# Hasil Uji Manual Model Bi-LSTM (4 Kelas)

Model: model_terbaik.pt
Akurasi test set: 98.9% | Macro F1: 0.989

## Ringkasan Pengujian
| Jenis Uji | Hasil | Temuan |
|-----------|-------|--------|
| Keyword eksplisit | 4/4 | Model andal pada kata kunci langsung |
| Bahasa informal | 3/4 | Lemah pada imbuhan (banjirnya → salah) |
| Deskriptif tanpa keyword | 2/4 | Lemah pada banjir tanpa kata "banjir" |
| Konteks menjebak | tertipu | Tidak bedakan faktual vs hipotetis |

## Detail Uji

### Berhasil tanpa keyword eksplisit (bukti model belajar pola)
- "tebing runtuh menimbun kendaraan" → LONGSOR (82.9%)
- "tanah bergetar warga berhamburan" → GEMPA (84.7%)

### Titik lemah teridentifikasi
- "air sungai meluap" → GEMPA (salah, harusnya banjir)
- "parah sih banjirnya" → LONGSOR (salah, imbuhan -nya)

## Keterbatasan Penelitian (untuk bab pembahasan)
1. Ketergantungan keyword: data banjir dari sumber dengan kata
   eksplisit, kurang mengenali deskripsi alternatif ("air meluap").
2. Tokenisasi sederhana: imbuhan (-nya, -an) membuat kata dikenali
   sebagai UNK. Perbaikan: stemming atau subword tokenization.
3. Deteksi topik bukan faktualitas: model mendeteksi tema bencana,
   tidak membedakan laporan nyata vs konteks hipotetis/fiksi.

## Saran Pengembangan
- Tambah data banjir deskriptif untuk variasi kosakata
- Terapkan stemming Bahasa Indonesia (Sastrawi)
- Pertimbangkan subword tokenization untuk menangani imbuhan