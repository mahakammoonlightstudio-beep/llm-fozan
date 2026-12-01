# FOZAN — Development Roadmap

Peta pengembangan Fozan Mini LLM, dari nol sampai bisa diajak ngobrol.
Versi ini adalah **v2**: struktur folder, arsitektur, dataset, dan evaluasi
dirombak setelah audit pipeline v1 (lihat [docs/DIAGNOSIS.md](docs/DIAGNOSIS.md)).

```
 [Tahap 0]      [Tahap 1]      [Tahap 2]       [Tahap 3]      [Tahap 4]       [Tahap 5]      [Tahap 6]
 Siapkan Data → Tokenizer  →  Arsitektur   →  Pretraining  →  Fine-tuning  →  Evaluasi   →  Inference
 prepare.py     tokenizer.py   model.py       pretrain.py     finetune.py     evaluate.py    chat.py
   │              │              │               │               │               │              │
   │              │              │               └── fozan_pretrain.pt ──┐        │              │
   │              │              │                                      ▼        │              │
   │              │              │                                   fozan_mini.pt ─┴──────────────┘
   └── vocab.json ┴──────────────┴───────── dipakai SEMUA tahap ────────────────┘
```

Perhatikan panah `vocab.json`: di v1 hanya `prepare.py` yang memakainya,
sedangkan `pretrain.py` membuat vocab sendiri — itu salah satu penyebab
marker `<USER>` rusak. Sekarang semua tahap memakai satu vocab yang sama.

## Status

| # | Tahap | File | Status |
|---|---|---|---|
| 0 | Siapkan Data | `scripts/prepare.py` + `tools/check_dataset.py` | ✅ selesai |
| 1 | Tokenizer | `fozan/tokenizer.py` | ✅ selesai (token spesial sungguhan) |
| 2 | Arsitektur | `fozan/model.py` | ✅ selesai (RoPE + GQA + SwiGLU) |
| 3 | Pretraining | `scripts/pretrain.py` | ⬜ **jalankan sendiri** (opsional) |
| 4 | Fine-tuning | `scripts/finetune.py` | ⬜ **jalankan sendiri** |
| 5 | Evaluasi | `scripts/evaluate.py` | ⬜ jalankan setelah Tahap 4 |
| 5b | Preference (DPO) | `scripts/preference.py` | ⬜ opsional, setelah Tahap 4 |
| 5c | RL berbasis reward | `scripts/reinforce.py` | ⬜ opsional, setelah 4/5b |
| 6 | Inference | `scripts/chat.py` | ✅ selesai (butuh checkpoint) |

Kode semua tahap sudah selesai dan lolos 14 smoke test. Yang belum ada adalah
**checkpoint hasil training** — itu bagianmu, lihat perintah di akhir dokumen.

---

## 0. Siapkan data — `scripts/prepare.py`

Membaca semua `data/datasets/*.txt`, mengambil pasangan percakapan, lalu:

* membangun **satu** `data/prepared/vocab.json` (4 token spesial + 66 karakter),
* melaporkan panjang token tiap contoh dan memastikan **semua contoh muat**
  di konteks model (v1 membuang 25 contoh tanpa pesan),
* memastikan teks pretraining ter-encode tanpa satu karakter pun hilang
  (`strict=True`),
* mendaftar file yang **disisihkan** di `data/disabled/`.

```cmd
python scripts/prepare.py
python tools/check_dataset.py
```

Keluaran yang benar:

```
Contoh       : 225 pasangan USER/ASSISTANT
Vocab        : 70 token (4 spesial + 66 karakter)
Token/contoh : min 32 | rata-rata 91 | max 185
Konteks model: 384 | semua contoh muat: ya
Disisihkan   : kamus_mentah.txt, mathematics.txt (folder disabled/, tidak ikut vocab & training)
Pretrain     : 29,736 karakter -> 29,736 token (0 karakter dibuang)
```

## Dataset: percakapan dulu

| Folder | File | Isi | Contoh |
|---|---|---|---|
| `data/datasets/` | `conversation.txt` | 13 kategori percakapan | **186** |
| `data/datasets/` | `kamus.txt` | definisi kata umum, pola `Apa itu X?` / `Apa arti kata X?` + pola jujur | **79** |
| `data/disabled/` | `kamus_mentah.txt` | daftar 29.923 kata KBBI tanpa definisi (sumber kurasi) | 0 (tidak dilatih) |
| `data/disabled/` | `mathematics.txt` | matematika | 56 (disisihkan) |

Alasan matematika disisihkan: sebelumnya 56 contoh matematika mengalahkan 30
contoh percakapan, sehingga pertanyaan apa pun dijawab dengan pola matematika.
Fozan sekarang difokuskan ke percakapan dulu; matematika bisa diaktifkan lagi
kapan saja (lihat `data/disabled/README.md`).

## 1. Tokenizer — `fozan/tokenizer.py`

Char-level, karena dataset masih kecil: tidak ada kata OOV dan model kecil
lebih mudah belajar. `<USER>`, `<ASST>`, `<END>`, `<PAD>` adalah **satu token
(id 0–3)**, bukan rangkaian karakter.

* `encode(strict=True)` gagal keras kalau ada karakter di luar vocab (dipakai
  saat menyiapkan data), `strict=False` untuk input user (dibuang + dilaporkan).
* `encode_prompt` / `encode_example` adalah satu-satunya cara menyusun prompt
  dan contoh training, jadi formatnya tidak bisa berbeda antar script.

## 2. Arsitektur — `fozan/model.py`

`FozanGPT`: decoder transformer **735.232 parameter** untuk CPU.

| Komponen | Pilihan | Alasan |
|---|---|---|
| Posisi | RoPE | 0 parameter, tidak ada tabel yang bisa salah ukuran |
| Attention | GQA (4 Q / 2 KV) | KV-cache separuh, decode lebih hemat |
| MLP | SwiGLU 8/3× | kualitas per parameter lebih baik dari GELU 4× |
| Norm | RMSNorm fused + QK-norm | murah dan stabil di lr 1e-3 |
| Bias | tidak ada | lebih sedikit parameter |
| Output | weight tying | embedding dipakai dua arah |

KV-cache diverifikasi **identik** dengan hitung-ulang penuh
(`tests/smoke_test.py` butir 5).

## 3. Pretraining — `scripts/pretrain.py`

Melatih model memprediksi token berikutnya pada data yang **sama** dengan
fine-tuning, dalam format chat (`<USER> q <END> <ASST> a <END>`), ±15,4 ribu
token train. Dulu tahap ini memakai teks mentah, lalu fine-tuning memakai
token spesial yang embedding-nya masih acak — model harus belajar format baru
di tengah LR tinggi.

Jujur soal batasnya: 15 ribu token tidak cukup untuk belajar bahasa umum.
Tahap ini **opsional** — gunanya hanya memberi warm start. Default sekarang
`--epochs 40` → otomatis **240 langkah** (6 langkah/epoch).

* Validasi 8 window tetap dari pasangan yang tidak dilatih.
* Bobot disimpan dari EMA di akhir jadwal LR (val terbaik tidak dipakai:
  di 22 contoh val, angka itu naik karena hafalan).

```cmd
python scripts/pretrain.py
python scripts/pretrain.py --epochs 80
python scripts/pretrain.py --steps 400
```

## 4. Instruction Fine-tuning — `scripts/finetune.py`

Tahap terpenting. Loss hanya dihitung pada token jawaban (pertanyaan jadi
konteks), dengan dynamic padding per batch.

* **225/225 contoh dilatih** (v1: 61 dari 86).
* Contoh di-encode sekali di awal (v1: tiap batch).
* Split val sama dengan `evaluate.py`, deterministik (27 contoh).
* Satu epoch = semua contoh kebagian tepat sekali (`epoch_batches`).
* **Bobot = EMA di akhir jadwal LR** (v1: langkah terakhir; v2 awal: val
  terbaik yang berhenti di epoch 3). Jumlah langkah otomatis: `--epochs 40`
  → 1020 langkah, naik sendiri saat dataset bertambah.
* Validasi memakai semua 27 contoh val tiap epoch (deterministik).
* **Probe generasi** (8 pertanyaan held-out, greedy) tiap 8 epoch; default
  checkpoint dipilih dari skor probe (`--select probe`), dengan fallback ke
  EMA final kalau probe tidak pernah membaik.

```cmd
python scripts/finetune.py
python scripts/finetune.py --epochs 50
python scripts/finetune.py --steps 800      :: manual
python scripts/finetune.py --no-pretrain
```

## 5. Evaluasi — `scripts/evaluate.py`

Fokus percakapan, dengan 43 uji dalam 13 kategori. Inilah perubahan terbesar
dari v1, yang mencampur "hafal" dengan "bisa":

| Label | Arti | Cara membaca |
|---|---|---|
| `[HAFAL]` | pertanyaannya ada di dataset (21 uji) | PASS = menghafal |
| `[BARU]` | pertanyaannya tidak ada (15 uji) | PASS = benar-benar bisa |

Ditambah:

* **skor per kategori** + bar, jadi kelihatan kategori mana yang lemah,
* **kesehatan output**: jawaban kosong, jawaban < 3 karakter, marker bocor
  (harus 0), jawaban yang mengulang pertanyaan,
* **konsistensi**: pertanyaan sama di-sampling 3×,
* **perplexity** pada split validasi yang sama, dihitung hanya di token jawaban.

```cmd
python scripts/evaluate.py
python scripts/evaluate.py --temp 0.2 --samples 3
```

## 6. Inference — `scripts/chat.py`

Satu engine (`fozan/chat.py`) dipakai CLI, evaluasi, dan demo web: prompt
dirakit `[USER] pertanyaan [END] [ASST]`, model menyambung sampai token
`<END>`, dengan temperature + top-k + top-p + repetition penalty.

```cmd
python scripts/chat.py
python scripts/chat.py "Halo, Fozan!"
python scripts/chat.py --temp 0.4 --rep 1.15
```

---

## Alur lengkap

```cmd
python tools/check_dataset.py  :: cek kualitas data (opsional, cepat)
python scripts/prepare.py      :: Tahap 0 — sekali, atau saat dataset berubah
python scripts/pretrain.py     :: Tahap 3 — opsional
python scripts/finetune.py     :: Tahap 4
python scripts/evaluate.py     :: Tahap 5
python scripts/chat.py         :: Tahap 6
```

## Setelah training: apa yang paling menaikkan kualitas

Urut sesuai dampak:

1. **Tambah contoh percakapan** (target 200–500 pasangan). Ini satu-satunya
   yang menaikkan kolom `[BARU]`. Jumlah langkah ikut naik otomatis.
2. **Variasikan cara bertanya** untuk kategori yang lemah. Contoh: kategori
   `terjemahan` gagal karena hanya 8 contoh; tambah 20 kalimat lain.
3. **Baru setelah itu** aktifkan matematika lagi, dengan rasio minimal
   2 percakapan : 1 matematika supaya tidak mendominasi.
4. **Perbesar model** hanya kalau data sudah cukup: `dim 192`, `layers 6`,
   `hidden` ikut otomatis. Pada 17 ribu token, model lebih besar hanya
   menghafal lebih cepat.

## Catatan teknis

* `checkpoints/legacy/` berisi kode & checkpoint v1. Tidak dipakai pipeline
  baru, aman dihapus.
* Semua path diambil dari `fozan/config.py`, jadi script bisa dijalankan dari
  mana pun.
* `fozan/trainer.py` adalah satu-satunya tempat loop training, perencanaan
  langkah (`plan_steps`), EMA, dan validasi deterministik — berlaku untuk
  pretrain maupun finetune.
