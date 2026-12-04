---
language:
- id
license: mit
task_categories:
- text-generation
pretty_name: Fozan-mini-meme SFT & Eval
tags:
- meme
- indonesian
- sft
- bpe
- tiny-llm
---

# Fozan-mini-meme SFT & Eval

Data terkurasi untuk **Fozan-mini-meme v1.0**, mini-LLM 1.000.142 parameter
bahasa Indonesia yang dilatih dari nol. Repo ini berisi pasangan SFT, tugas
evaluasi held-out, manifest split per-grup, korpus tambahan untuk BPE/pretrain,
dan laporan kurasi.

- Model: [`MrFozan/fozan-mini-meme`](https://huggingface.co/MrFozan/fozan-mini-meme)
- Kode: [`mahakammoonlightstudio-beep/llm-fozan`](https://github.com/mahakammoonlightstudio-beep/llm-fozan)
- Sumber: [`wittalistiyaningrum/corpus-image-meme-indonesia`](https://huggingface.co/datasets/wittalistiyaningrum/corpus-image-meme-indonesia) (MIT)

## Isi repo

| File | Isi |
|---|---|
| `meme_id.txt` | 2.357 pasangan SFT terformat blok (`GROUP`, `USER`, `ASSISTANT`) |
| `meme_eval.jsonl` | 187 tugas held-out; field `kind`, `group`, `prompt`, `reference` |
| `meme_split.json` | manifest split per-grup: `seed`, `val_fraction`, `train`, `val` |
| `meme_corpus.txt` | korpus teks mentah terkurasi untuk BPE & pretrain (bukan SFT) |
| `meme_build_report.json` | statistik kurasi, topik, template, dan output |
| `LICENSE` | MIT |

## Format SFT

Satu blok = satu pasangan; blok dipisah baris 60 karakter `=`.

```text
============================================================

GROUP: meme-0000
USER: Apa makna meme berikut? ...
ASSISTANT: Teks di meme itu: "..." 
```

`GROUP` menandai meme asal. Split dilakukan per-grup, bukan per-baris, supaya
meme yang sama tidak muncul di train dan validasi. Jawaban boleh multi-baris
di sumber; parser `fozan/data.py` menggabungkannya menjadi satu baris.

## Statistik kurasi

Dari 2.687 baris mentah:

| Tahap | Jumlah |
|---|---:|
| label aman (`Non Toxic` / `Neutral` / `Netral`) | 2.088 |
| diblokir (kata kasar, seksual, kekerasan, politik, agama) | 433 |
| tidak lengkap | 298 |
| duplikat | 4 |
| bukan meme | 71 |
| bersih | 1.282 |
| selaras dengan pasangan | 954 |
| pasangan generated | 2.206 |
| contoh inti (identitas/istilah/caption) | 151 |
| **total pasangan SFT** | **2.357** |

Split (seed 1337, val 12%):

| Level | Train | Val | Total |
|---|---:|---:|---:|
| grup | 1.135 | 154 | 1.289 |
| pasangan SFT | 2.118 | 239 | 2.357 |

Tugas evaluasi: **187** dari **76 grup validasi** — 27 caption, 40 explain,
40 reaction, 40 text, 40 topic. Tidak ada prompt eval yang dipakai SFT;
`tools/check_dataset.py` memeriksa kebocoran grup/prompt.

## Cara memakai

Unduh file yang dibutuhkan:

```bash
hf download MrFozan/fozan-mini-meme-dataset meme_id.txt \
  --repo-type dataset --local-dir data/datasets
hf download MrFozan/fozan-mini-meme-dataset meme_corpus.txt \
  --repo-type dataset --local-dir data/extra
```

Atau bangun ulang dari sumber dan verifikasi:

```bash
git clone https://github.com/mahakammoonlightstudio-beep/llm-fozan.git
cd llm-fozan
python scripts/build_meme_dataset.py --no-download
python scripts/prepare.py
python tools/check_dataset.py
```

`build_meme_dataset.py` mengunduh CSV sumber bila `data/raw/` belum ada.
`prepare.py` wajib dijalankan setelah data berubah karena vocab/merge BPE
dihitung dari `data/datasets/*` + `data/extra/*`.

## Sumber & lisensi

Data turunan dari
[`wittalistiyaningrum/corpus-image-meme-indonesia`](https://huggingface.co/datasets/wittalistiyaningrum/corpus-image-meme-indonesia),
lisensi MIT. Kurasi, format SFT, split, dan tugas evaluasi dalam repo ini
dirilis dengan lisensi **MIT**; atribusi ke sumber dipertahankan. Teks meme
adalah karya pengguna internet dan dapat mengandung nama/tokoh; gunakan dengan
hati-hati.

## Batasan

1. Kurasi otomatis berbasis aturan; tidak menggantikan audit manusia.
2. Data sumber berisi caption/komentar informal, termasuk sarkasme dan
   konteks budaya yang tidak selalu terbaca model.
3. Tugas evaluasi kecil (187) dan dipakai juga untuk memilih checkpoint,
   sehingga skor model bersifat *selection-optimistic*.
4. Dataset bukan korpus pengetahuan umum dan tidak dimaksudkan untuk
   klasifikasi safety.
