---
language:
- id
license: mit
library_name: pytorch
pipeline_tag: text-generation
inference: false
tags:
- tiny-llm
- from-scratch
- indonesian
- meme
- bpe
- cpu
datasets:
- MrFozan/fozan-mini-meme-dataset
---

# Fozan-mini-meme v1.0

Mini-LLM **1.000.142 parameter** yang dilatih dari nol untuk obrolan, caption,
dan pemahaman meme Indonesia. Model sengaja dibatasi ke domain meme: bukan
asisten serba tahu, tidak bisa melihat gambar, dan tidak punya akses internet.

> **Penting:** bobot ini adalah checkpoint PyTorch kustom (`FozanGPT`), bukan
> model `transformers`. Muat lewat kode di
> [GitHub](https://github.com/mahakammoonlightstudio-beep/llm-fozan), bukan
> dengan `AutoModel.from_pretrained`.

## Hasil terukur

| Tahap | Hasil |
|---|---|
| Pretrain | 30 epoch / 13.440 langkah, val **0.5015**, 516 detik |
| Finetune | 60 epoch / 3.960 langkah, EMA val 4.6545, probe 8/14, 175 detik |
| Per-epoch | 60 checkpoint EMA disimpan; 14 kandidat (1–60) dievaluasi |
| **Rilis (epoch 16)** | exact 0,0%, token F1 **9,6%**, contain 6,4%, probe 6/14, val 3.2719 |
| Benchmark-only (epoch 1) | exact 1,1%, F1 **13,2%**, contain 4,8%; chat identitas gagal |
| Benchmark-only (epoch 2) | exact 1,1%, F1 11,4%, contain 5,3%; obrolan tidak konsisten |
| Epoch 60 (pembanding) | exact 0,0%, F1 9,4%, contain 6,4% |

Evaluasi rilis per jenis tugas (187 tugas held-out):

| Jenis | n | exact | F1 | contain |
|---|---:|---:|---:|---:|
| caption | 27 | 0,0% | 3,5% | 0,0% |
| explain | 40 | 0,0% | 13,5% | 0,0% |
| reaction | 40 | 0,0% | 13,5% | 0,0% |
| text | 40 | 0,0% | 3,5% | 0,0% |
| topic | 40 | 0,0% | 12,0% | 30,0% |
| **total** | **187** | **0,0%** | **9,6%** | **6,4%** |

### Kenapa epoch 16, bukan epoch 1?

Epoch 1 memang menang F1 (13,2%), tetapi jawaban "Halo, kamu siapa?" ngawur.
Epoch 2 (F1 11,4%) juga tidak konsisten saat obrolan. Epoch 16 dipilih dengan
filter probe minimal 0,4 dan pemeriksaan obrolan manual: F1 9,6% (sedikit di
atas epoch 60 yang 9,4%) sambil mempertahankan identitas, penjelasan meme,
caption, dan arti "wkwk". Epoch 1/2 disimpan terpisah sebagai benchmark, bukan
rilis.

Karena kandidat dipilih dan dievaluasi pada 187 tugas held-out yang sama,
skor checkpoint terpilih sedikit *selection-optimistic*. Untuk klaim
generalisasi, ukur pada tugas baru yang tidak dipakai memilih.

## Arsitektur

| Properti | Nilai |
|---|---|
| Parameter | 1.000.142 (weight tying, tanpa bias) |
| Layer / dim | 7 / 104 |
| Attention | GQA, 4 query head / 2 KV head, head_dim 26 |
| MLP | SwiGLU, hidden 280 |
| Normalisasi | RMSNorm + QK-norm |
| Posisi | RoPE, base 10.000 |
| Konteks | 256 token |
| Tokenizer | BPE subword, vocab 1536 (5 token spesial) |
| Dropout | 0,05 |

Token spesial selalu id 0–4: `<PAD>`, `<USER>`, `<ASST>`, `<END>`, `<UNK>`.
Karakter di luar vocab dipetakan ke `<UNK>`, bukan dibuang diam-diam.

## Isi repo

| File | Isi |
|---|---|
| `fozan_mini_meme.pt` | **rilis**: EMA epoch 16 |
| `fozan_mini_meme_evalbest_epoch1.pt` | benchmark F1 13,2%; chat identitas gagal |
| `fozan_mini_meme_evalbest_epoch2.pt` | benchmark F1 11,4%; obrolan tidak konsisten |
| `fozan_mini_meme_final.pt` | EMA epoch 60 |
| `fozan_meme_pretrain.pt` | warm start pretrain (30 epoch) |
| `vocab.json` | vocab BPE 1536 token + merges |
| `config.json` | metadata arsitektur |
| `results.json` | eval rilis + perbandingan 14 kandidat |
| `LICENSE` | MIT |

Checkpoint sudah berisi arsitektur, vocab, dan metadata; tidak perlu file
sampingan saat memuat.

## Cara pakai

```bash
git clone https://github.com/mahakammoonlightstudio-beep/llm-fozan.git
cd llm-fozan
pip install -r requirements.txt huggingface_hub

hf download MrFozan/fozan-mini-meme fozan_mini_meme.pt --local-dir checkpoints
python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt
```

Satu pertanyaan tanpa REPL:

```bash
python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt \
  --question "Bikin caption meme tentang kerja lembur."
```

Evaluasi held-out:

```bash
python tools/eval_meme.py --checkpoint checkpoints/fozan_mini_meme.pt --show 2
```

Model berjalan di CPU; GPU tidak wajib. Sampling default: temperature 0,3,
top-k 20, top-p 0,85, repetition penalty 1,25. Jawaban berhenti di `<END>`
atau newline, maksimal 120 token baru.

### Contoh keluaran sebenarnya (epoch 16)

```text
Kamu : Halo, kamu siapa?
Fozan: Halo! Aku Fozan Mini Meme v1.0, model kecil yang belajar dari ribuan meme Indonesia.

Kamu : Apa itu meme?
Fozan: Meme itu ide, gambar, atau teks lucu yang disebar ulang dan diubah-ubah di internet.

Kamu : Bikin caption meme tentang kerja lembur.
Fozan: Lembur sampai malam, pulang bawa laptop, besok tetap harus senyum di meeting.

Kamu : Apa arti wkwk?
Fozan: Wkwk itu tiruan suara tawa. Semakin banyak w-nya, biasanya semakin ngakak.
```

Model tidak mengingat percakapan dan tidak bisa melihat gambar; kirim deskripsi
atau teks meme sebagai teks.

## Data & training

Dataset SFT: **2.357 pasangan** dari 954 meme terkurasi, split per-grup
**2.118 train / 239 val** (1.135 / 154 grup). Sumber:
[`wittalistiyaningrum/corpus-image-meme-indonesia`](https://huggingface.co/datasets/wittalistiyaningrum/corpus-image-meme-indonesia)
(MIT). Dataset hasil kurasi, eval held-out, dan manifest split tersedia di
[`MrFozan/fozan-mini-meme-dataset`](https://huggingface.co/datasets/MrFozan/fozan-mini-meme-dataset).

Pipeline: BPE 1536 → pretrain 30 epoch pada format chat + korpus meme →
finetune 60 epoch dengan EMA dan probe tiap 8 epoch. Training dijalankan di
Kaggle dengan **2× Tesla T4**, DDP 2 proses, AMP fp16. Kernel:
[`fozan-mini-meme-v1-epochs-2`](https://www.kaggle.com/code/mahakammoonlight/fozan-mini-meme-v1-epochs-2).

## Batasan

1. Model 1 juta parameter; kapasitas dan pengetahuan dunia sangat terbatas.
2. Spesialis meme Indonesia informal, bukan asisten umum.
3. Tidak bisa melihat gambar, tidak punya memori percakapan, tanpa internet.
4. Evaluasi hanya 187 tugas dari 76 grup validasi; skor rendah dan
   *selection-optimistic*.
5. Dataset sudah difilter otomatis, tetapi caption/komentar sumber tetap punya
   keterbatasan. Audit data sebelum penggunaan baru.
6. Tidak ada safety tuning khusus; jangan pakai untuk nasihat medis, hukum,
   atau keuangan.

## Lisensi

Kode dan bobot: **MIT**. Data turunan bersumber dari dataset MIT
`wittalistiyaningrum/corpus-image-meme-indonesia`; atribusi dipertahankan.
Lihat [`LICENSE`](https://github.com/mahakammoonlightstudio-beep/llm-fozan/blob/main/LICENSE).
