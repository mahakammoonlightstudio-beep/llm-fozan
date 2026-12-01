---
language:
  - id
license: mit
library_name: pytorch
pipeline_tag: text-generation
tags:
  - text-generation
  - indonesian
  - character-level
  - from-scratch
  - cpu
  - tiny-llm
---

# Fozan Mini

[![GitHub](https://img.shields.io/badge/GitHub-source-181717?logo=github)](https://github.com/mahakammoonlightstudio-beep/llm-fozan)
[![Dataset](https://img.shields.io/badge/%F0%9F%93%9A-Dataset-ffd21e)](https://huggingface.co/datasets/MrFozan/fozan-mini-dataset)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%96-Space%20Demo-ffd21e)](https://huggingface.co/spaces/MrFozan/fozan-mini-demo)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/mahakammoonlightstudio-beep/llm-fozan/blob/main/LICENSE)

Mini-LLM **735.232 parameter** yang dilatih **dari nol** di CPU laptop
(Intel i3-1215U, 8 GB RAM, tanpa GPU) dengan dataset percakapan bahasa
Indonesia buatan sendiri.

Bukan model besar. Ini bukti bahwa melatih LLM sendiri bisa dilakukan
tanpa GPU dan tanpa biaya besar — dan semua kode, data, serta bobotnya
dirilis open source.

## Detail model

| Bagian | Nilai |
|---|---|
| Arsitektur | decoder transformer (pre-norm) |
| Posisi | RoPE (rotary, 0 parameter posisi) |
| Attention | GQA — 4 query head, 2 KV head |
| MLP | SwiGLU, hidden 344 |
| Normalisasi | RMSNorm fused + QK-norm |
| Tokenizer | char-level, 70 token (4 spesial + 66 karakter) |
| Parameter | 735.232 |
| Layer / Dim / Konteks | 4 / 128 / 384 karakter |
| Output | weight tying (embedding = head) |
| Checkpoint utama | `checkpoints/fozan_mini.pt` (SFT) |

Optimasi CPU: SDPA (kernel fused PyTorch), KV-cache saat generate,
dynamic padding per batch, dataset di-encode sekali, dan INT8 opsional
di `scripts/chat.py`.

## Data training

**225 contoh bahasa Indonesia**: 186 percakapan dalam 13 kategori

sapaan · identitas · kemampuan · batasan · keamanan/etika · empati ·
klarifikasi · terjemahan · ringkasan · penjelasan · menulis · sopan santun ·
obrolan

plus **39 entri kamus mini** (`data/datasets/kamus.txt`): lima pola tanya
(`Apa itu X?`, `Apa arti kata X?`, dst.) → jawaban definisi satu kalimat.
Kata langka sengaja dilatih dijawab "tidak tahu" agar model tidak mengarang.

Semua jawaban sengaja pendek (rata-rata 60 karakter) supaya model kecil ini
mudah meniru gayanya. Dataset matematika (56 contoh) disisihkan di
`data/disabled/` agar tidak mendominasi gaya jawaban. Lihat repositori
GitHub untuk data lengkap dan analisis kegagalan pipeline sebelumnya.

Dataset yang sama tersedia dalam format Hugging Face Datasets (198 train /
27 validation, field `messages` siap pakai):

**📚 https://huggingface.co/datasets/MrFozan/fozan-mini-dataset**

## Cara pakai

Clone repo model ini, lalu jalankan:

```bash
pip install -r requirements.txt
python scripts/chat.py "Siapa kamu?"
```

Atau lewat Python:

```python
from fozan.chat import ChatEngine

engine = ChatEngine("checkpoints/fozan_mini.pt")
print(engine.answer("Siapa kamu?"))
```

### Memakai langsung dari Hugging Face

```python
from huggingface_hub import hf_hub_download
from fozan.chat import ChatEngine

ckpt = hf_hub_download(
    "MrFozan/fozan-mini",
    "checkpoints/fozan_mini.pt",
)
engine = ChatEngine(ckpt)
print(engine.answer("Halo, Fozan!"))
```

Model di-host di akun Hugging Face **MrFozan**.

## Contoh output

```text
Kamu  : Siapa kamu?
Fozan : Aku Fozan, asisten AI berbasis teks. Aku bisa menjelaskan,
        merangkum, menulis draf, dan menerjemahkan.

Kamu  : Halo, Fozan!
Fozan : Halo! Aku Fozan. Ada yang bisa kubantu hari ini?
```

Output bersifat stokastik; contoh di atas dihasilkan dengan temperature
0.3, top-k 20, top-p 0.85, dan repetition penalty 1.25 (default proyek).

## Checkpoint yang tersedia

| File | Tahap | Catatan |
|---|---|---|
| `checkpoints/fozan_mini.pt` | SFT | **disarankan**; dipilih lewat probe, val 2,9433 |
| `checkpoints/fozan_dpo.pt` | DPO | margin preferensi naik, tapi mudah over-DPO |
| `checkpoints/fozan_rl.pt` | RL (RAFT) | rejection sampling dengan reward rubric |
| `checkpoints/fozan_pretrain.pt` | Pretraining | warm start bahasa, belum ikut instruksi |

Semua checkpoint juga tersedia sebagai aset
[GitHub Releases v2.0.0](https://github.com/mahakammoonlightstudio-beep/llm-fozan/releases/tag/v2.0.0).

Hasil evaluasi SFT pada 43 uji: **20/21 hafalan** dan **7/22 kemampuan
baru**. Angka `[BARU]` adalah ukuran yang paling jujur untuk melihat
apakah model benar-benar bisa, bukan sekadar menghafal dataset.

## Batasan (penting)

* **225 contoh belum cukup untuk generalisasi.** Model ini menghafal gaya
  jawaban dataset; pertanyaan yang jauh berbeda akan dijawab ngawur.
  `scripts/evaluate.py` memisahkan uji `[HAFAL]` dan `[BARU]` supaya batas
  ini terlihat.
* Char-level: konteks 384 karakter hanya sekitar 2–4 kalimat.
* Tidak punya akses internet, jadi tidak tahu berita atau data terbaru.
* Bukan untuk fakta penting, hitungan besar, atau nasihat apa pun.
* Bahasa Indonesia santai; campuran istilah Inggris terbatas.
* Model bisa mengulang atau menghasilkan kalimat yang tidak masuk akal.
  Jangan gunakan output-nya tanpa memeriksa ulang.

## Pelatihan

Pipeline dua tahap:

1. **Pretraining** pada teks mentah (40 epoch, 280 langkah).
2. **Instruction fine-tuning (SFT)** dengan loss masking — loss hanya
   dihitung pada token jawaban (60 epoch, 1020 langkah, lr 1e-3, batch 12).

Checkpoint yang diunggah adalah EMA dari epoch 52 yang dipilih berdasarkan
skor probe generasi (3/8), bukan val loss terendah. DPO dan RL adalah
eksperimen opsional; lihat GitHub untuk detail dan angka lengkap.

## Repositori dan dataset

Kode lengkap, evaluasi, dan analisis kegagalan pipeline versi sebelumnya:

**https://github.com/mahakammoonlightstudio-beep/llm-fozan**

Dataset percakapan (format `messages`):

**https://huggingface.co/datasets/MrFozan/fozan-mini-dataset**

Demo interaktif — model berjalan langsung di browser, tanpa server:

**https://huggingface.co/spaces/MrFozan/fozan-mini-demo**

## 🤝 Dukung perkembangan Fozan

Fozan dikembangkan sendirian di laptop biasa dan dirilis open source
(MIT). Kalau proyek ini berguna, dukunganmu membantu biaya perangkat,
listrik, dan waktu pengembangan:

| Platform | Link |
|---|---|
| 🇮🇩 **Saweria** | https://saweria.co/MahakamMoonStudio |
| 🌍 **PayPal** | https://www.paypal.com/paypalme/mrfozan |
| 🎁 **Sociabuzz** | https://sociabuzz.com/mahakam_moonlight_studio/tribe |

Terima kasih. Semua kode dan bobot model tetap gratis untuk siapa saja.

## Sitasi

```bibtex
@misc{fozanmini2026,
  title  = {Fozan Mini: 735K-parameter Indonesian char-level LLM trained from scratch on CPU},
  author = {Mahakam Moonlight Studio},
  year   = {2026},
  url    = {https://github.com/mahakammoonlightstudio-beep/llm-fozan}
}
```

## Lisensi

MIT — bebas dipakai, diubah, dan didistribusikan dengan tetap mencantumkan
hak cipta. Lihat [`LICENSE`](https://github.com/mahakammoonlightstudio-beep/llm-fozan/blob/main/LICENSE).
