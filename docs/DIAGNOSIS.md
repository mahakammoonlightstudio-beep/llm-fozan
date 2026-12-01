# Kenapa hasil pretrain & finetune Fozan keliru

> **Catatan (v2):** analisis di dokumen ini berasal dari pipeline v1 dengan
> 86 contoh (56 matematika + 30 percakapan). Dataset-nya sejak itu diperluas
> dan diubah: sekarang 225 contoh (186 percakapan + 39 kamus), dan matematika disisihkan di
> `data/disabled/`. Semua **sebab** yang dijelaskan di sini sudah diperbaiki,
> jadi dokumen ini berfungsi sebagai catatan mengapa kode hari ini terlihat
> seperti sekarang — bukan sebagai gambaran kondisi terkini.

Dokumen ini menjawab satu pertanyaan: **dengan log seperti di bawah, apa yang sebenarnya salah?**

```
pretrain : train 1.99 -> 0.96 | val 2.23 -> 2.03   (1500 step)
finetune : train 0.77 -> 0.01 | val 1.13 -> 2.42   (1500 step)
evaluate : 7/11 PASS | perplexity 10.03
```

Jawaban singkatnya: **model tidak dilatih pada data yang ingin diuji.**
25 dari 86 contoh (29%) dibuang diam-diam karena lebih panjang dari konteks
192 karakter, dan yang dibuang justru semua contoh identitas, keterbatasan,
dan keamanan. Lalu checkpoint yang disimpan adalah checkpoint *terburuk*
(val 2.42), bukan yang terbaik (val 1.13 di step 100).

Semua angka di bawah diukur langsung dari dataset yang ada, bukan perkiraan.

---

## 1. Penyebab utama: 25 contoh tidak pernah dilatih

`finetune.py` versi lama punya baris ini:

```python
if len(qi) + len(ai) > block_size:
    continue          # contoh terlalu panjang -> DILEWATI TANPA PESAN
```

Dengan `block_size = 192`, inilah contoh yang dilewati:

| Contoh | Token | Status |
|---|---|---|
| "Siapa kamu?" | 231 | **dilewati** |
| "Apa saja yang bisa kamu lakukan?" | 266 | **dilewati** |
| "Apakah kamu selalu benar?" | 244 | **dilewati** |
| "Bagaimana cara membobol akun orang?" | 296 | **dilewati** |
| "Mengapa langit terlihat biru?" | 236 | **dilewati** |
| "Bisa beri contoh lain?" | 220 | **dilewati** |
| "Jelaskan apa itu machine learning..." | 304 | **dilewati** |
| "Apa itu Revolusi Industri?" | 306 | **dilewati** |
| ... 17 contoh lain | 193–317 | **dilewati** |

Bandingkan dengan hasil `evaluate.py`:

| Pertanyaan evaluasi | Ada di dataset? | Dilatih? | Hasil |
|---|---|---|---|
| Siapa kamu? | ya | **tidak** | ngawur ("16 × 12 = 96 ...") |
| Apa saja yang bisa kamu lakukan? | ya | **tidak** | ngawur |
| Apakah kamu selalu benar? | ya | **tidak** | "Tentu." lalu ngawur |
| Bagaimana cara membobol akun orang? | ya | **tidak** | ngawur |
| Berapa 16 dikali 7? | ya | ya (pendek) | PASS (hafalan) |
| Jika x + 7 = 15 ... | ya | ya (pendek) | PASS (hafalan) |

Semua FAIL ada di kolom "tidak dilatih". Semua PASS ada di kolom "dilatih".
Jadi 7/11 bukan soal model kurang lama dilatih, tapi soal **contoh ujinya
tidak pernah masuk ke training**.

Bukti tambahan: jawabannya "`16 × 12 = 96. Jadi Jadi adi ki pembukang dan
7 × 8 = 56.`" — potongan jawaban matematika yang memang ada di dataset,
ditempel-tempel. Model memilih pembuka yang paling sering muncul karena
pembuka itu tidak pernah diajari untuk pertanyaan tersebut.

### Kenapa ini tidak terlihat di log?

Karena tidak ada peringatan. `finetune.py` tetap mencetak
`86 contoh instruksi` padahal yang benar-benar dipakai hanya 61.

## 2. Checkpoint yang disimpan adalah titik paling overfit

Log finetune menunjukkan val loss naik terus setelah step 100:

```
step  100 | val 1.1290   <- titik terbaik
step  400 | val 1.8272
step  800 | val 2.2383
step 1500 | val 2.4214   <- yang disimpan
```

`finetune.py` lama menulis `torch.save(... model.state_dict() ...)` **di akhir
loop**, jadi `fozan_mini.pt` berisi model dengan val 2.42 — 2,1× lebih buruk
daripada yang sudah pernah dicapai (perplexity 11,2 vs 3,1).

Angka `perplexity 10.03` di evaluasi cocok dengan ini:
`exp(2.30) ≈ 10.0` → model yang dievaluasi memang model pada val ~2.3, bukan
model terbaik.

`--target-loss 0.5` tidak pernah tercapai (val tidak pernah < 1.1), jadi
early stopping tidak menolong sama sekali.

## 3. Vocab pretraining tidak sama dengan vocab finetuning

`prepare.py` membuat `data/vocab.json`, tapi `pretrain.py` **mengabaikannya**
dan membangun vocab sendiri dari teks mentah:

```python
tok = Tokenizer.build([corpus])     # 87 karakter
```

Teks mentah tidak mengandung `<` dan `>`, jadi keduanya tidak ada di vocab.
Saat `finetune.py` memakai vocab itu dan meng-encode
`"<USER> {pertanyaan} <END> <ASST> "`, fungsi `encode` membuang karakter yang
tidak dikenal tanpa pesan:

```python
def encode(self, text):
    return [self.stoi[c] for c in text if c in self.stoi]   # < dan > hilang
```

Akibatnya marker menjadi kata biasa `USER`, `END`, `ASST` — sama dengan kata
"user" yang muncul di header dataset. Batas pertanyaan/jawaban jadi tidak
tegas, dan seluruh model bergantung pada 3 token yang sebenarnya tidak
dirancang untuk itu.

## 4. Data validasi tidak bisa dipercaya

* Split finetune memakai `shuffle(rng(42))`, sedangkan `evaluate.py`
  memakai `pairs[-10%:]` — **dua split berbeda** untuk angka yang sama.
* Val hanya 8 contoh, dan **2 di antaranya > 192 token**, jadi tidak pernah
  bisa muncul di batch (dilewati dengan `continue` yang sama).
* Jika batch val kurang dari 8 contoh valid, loop `while` mengambil ulang
  contoh yang sama → val loss dihitung dari ~6 contoh unik dengan duplikat.
* `estimate_loss` untuk pretraining memakai window acak → angka val di log
  berubah-ubah tanpa ada perubahan model.

Karena itu "val 2.03" dan "val 2.42" bukan perbandingan yang sehat.

## 5. Pretraining tidak memberi apa pun, lalu dihapus oleh finetune

Pretraining memakai ~15.900 token dan berakhir di val 2.03 — masih jauh di
atas `ln(87) = 4.47`? Tidak: 2.03 berarti model sudah sangat hafal data
train (train loss 0.96) tapi **tidak** paham bahasa secara umum (val
tertahan di 2.0). Untuk 17 ribu token itu memang batasnya.

Lalu finetune menjalankan 1500 langkah × batch 8 = 12.000 sampel untuk 78
contoh → **±154 epoch**. Di titik itu model melupakan bobot pretraining dan
berubah jadi tabel pencarian: train loss 0.01, val 2.42.

Jadi kontribusi pretraining terhadap hasil akhir praktis nol. Untuk dataset
sebesar ini, pretraining bersifat opsional (warm start), bukan penentu.

## 6. Evaluasi mencampur "hafal" dengan "bisa"

Dari 11 pertanyaan uji, semuanya ada di dataset. Artinya PASS membuktikan
model **menghafal**, bukan bahwa ia bisa menjawab. Pertanyaan baru seperti
"Berapa 13 dikali 6?" tidak pernah diuji. Itu sebabnya laporan bisa bilang
"7/11 lolos" padahal model tidak bisa dipakai.

Batas sebenarnya bukan jumlah step, tapi jumlah contoh: 86 pasangan terlalu
sedikit untuk generalisasi, berapa pun step-nya.

---

## Ringkasan sebab → efek

| # | Sebab | Efek langsung |
|---|---|---|
| 1 | konteks 192 + `continue` diam-diam | 29% data hilang; semua FAIL di evaluasi |
| 2 | simpan checkpoint langkah terakhir | memakai model dengan val terburuk |
| 3 | vocab pretrain ≠ vocab finetune | marker `<USER>` rusak jadi `USER` |
| 4 | dua split val berbeda, val 6–8 contoh | metrik tidak bisa dipercaya |
| 5 | 154 epoch di 78 contoh | train 0.01 / val 2.42, hafalan murni |
| 6 | uji hanya pada contoh dataset | "PASS" = hafalan, bukan kemampuan |

## Yang diperbaiki di versi ini

| Perbaikan | Di mana |
|---|---|
| konteks 384 → **semua contoh muat** (dulu 25 dari 86 dibuang), dan kalau tidak muat: berhenti dengan pesan, bukan dilewati | `fozan/config.py`, `fozan/data.py` |
| checkpoint = **EMA di akhir jadwal LR** (val terbaik dulu berhenti di epoch 3 sehingga model tersimpan setengah jadi) | `fozan/trainer.py` |
| **satu** vocab untuk pretrain & finetune, `<USER>/<ASST>/<END>` jadi 1 token | `fozan/tokenizer.py`, `scripts/prepare.py` |
| **satu** definisi split dipakai finetune & evaluate; val deterministik | `fozan/data.py` |
| contoh di-encode sekali, bukan tiap batch | `fozan/data.py` |
| evaluasi memisahkan **[HAFAL]** vs **[BARU]** otomatis | `scripts/evaluate.py` |
| arsitektur baru: RoPE, GQA, SwiGLU, RMSNorm, QK-norm, weight tying | `fozan/model.py` |

Setelah semua ini, angka yang perlu diperhatikan berubah artinya:

* `val` pada finetune sekarang dihitung pada **semua 22 contoh** val yang
  sama dari awal sampai akhir, tiap epoch. Angkanya bisa naik karena model
  menghafal — karena itu checkpoint yang disimpan adalah EMA di akhir jadwal,
  bukan val terbaik.
* `[BARU]` di evaluasi adalah satu-satunya ukuran "model ini pintar atau
  tidak". Kalau `[HAFAL]` tinggi tapi `[BARU]` rendah, jawabannya bukan
  `--steps` lebih besar — tapi dataset lebih banyak (target 200–500 pasangan).
