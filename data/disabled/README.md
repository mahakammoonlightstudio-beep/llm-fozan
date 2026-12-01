# Dataset yang disisihkan

Folder ini **tidak dibaca** oleh `scripts/prepare.py`, jadi isinya tidak ikut
membentuk vocab, tidak ikut pretraining, dan tidak ikut fine-tuning.

## Isi

| File | Keterangan |
|---|---|
| `mathematics.txt` | 56 contoh matematika (aritmetika, pecahan, aljabar, geometri, statistika, logika, soal cerita) |

## Kenapa disisihkan

Fozan sekarang difokuskan ke **percakapan umum** dulu. Dataset matematika
dibuat lebih banyak daripada percakapan (56 vs 30), sehingga model menyerap
bias: pertanyaan apa pun dijawab dengan pola matematika ("16 × 12 = 96 ...").
Itu salah satu penyebab jawaban ngawur di evaluasi versi lama.

Dengan memisahkannya, model hanya belajar satu gaya jawaban percakapan, dan
evaluasi jadi mudah dibaca.

## Cara mengaktifkan lagi

```cmd
move data\disabled\mathematics.txt data\datasets\mathematics.txt
python scripts/prepare.py
```

Setelah itu `scripts/prepare.py` akan menghitung ulang vocab dan panjang
contoh, dan `scripts/finetune.py` otomatis menaikkan jumlah langkah mengikuti
ukuran data. Jalankan `python scripts/evaluate.py` untuk melihat efeknya.

Catatan: kalau matematika diaktifkan lagi, sebaiknya tambah juga contoh
percakapan lebih banyak supaya proporsinya tidak didominasi matematika
(rasio yang sehat: minimal 2 contoh percakapan untuk 1 contoh matematika).
