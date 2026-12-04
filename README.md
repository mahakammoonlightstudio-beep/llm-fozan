# Fozan-mini-meme v1.0

Mini-LLM **1.000.142 parameter** yang dilatih dari nol untuk obrolan, caption,
dan pemahaman meme Indonesia. Model sengaja dibatasi ke domain meme: bukan
asisten serba tahu, tanpa kemampuan melihat gambar, dan tanpa akses internet.

| Properti | Nilai |
|---|---|
| Parameter | 1.000.142 (weight tying, tanpa bias) |
| Arsitektur | decoder Transformer: RoPE, GQA, SwiGLU, RMSNorm, QK-norm |
| Layer / dim | 7 / 104 |
| Konteks | 256 token |
| Tokenizer | BPE subword, vocab 1536 (5 token spesial) |
| Data SFT | 2.357 pasangan dari 954 meme terkurasi |
| Split | per-grup meme, manifest eksplisit (2118 train / 239 val) |
| Evaluasi | 187 tugas held-out dari 76 grup validasi |
| Sumber data | `wittalistiyaningrum/corpus-image-meme-indonesia` (Hugging Face, MIT) |

> **Checkpoint rilis:** `checkpoints/fozan_mini_meme.pt` (epoch 16, 1.000.142
> parameter), dilatih di Kaggle dengan **2× Tesla T4** dan DDP 2 proses. File
> bobot tidak masuk git (`.gitignore`); unduh dari
> [model Hugging Face](https://huggingface.co/MrFozan/fozan-mini-meme).
> `..._evalbest_epoch1.pt` adalah benchmark-only; `..._final.pt` adalah
> checkpoint epoch 60.

## Rilis

| Artefak | Tautan |
|---|---|
| Kode | [GitHub `llm-fozan`](https://github.com/mahakammoonlightstudio-beep/llm-fozan) |
| Model + bobot | [Hugging Face `MrFozan/fozan-mini-meme`](https://huggingface.co/MrFozan/fozan-mini-meme) |
| Dataset SFT + eval | [Hugging Face `MrFozan/fozan-mini-meme-dataset`](https://huggingface.co/datasets/MrFozan/fozan-mini-meme-dataset) |
| Training GPU T4 x2 | [Kaggle `fozan-mini-meme-v1-epochs-2`](https://www.kaggle.com/code/mahakammoonlight/fozan-mini-meme-v1-epochs-2) |

Kartu model dan kartu dataset disimpan di repo ini sebagai
[`HF_CARD.md`](HF_CARD.md) dan [`HF_DATASET_CARD.md`](HF_DATASET_CARD.md).

### Hasil terukur v1.0

| Tahap | Hasil |
|---|---|
| Pretrain | 30 epoch / 13.440 langkah, val **0.5015**, 516 detik |
| Finetune | 60 epoch / 3.960 langkah, EMA val 4.6545, probe 8/14, 175 detik |
| Per-epoch | 60 checkpoint EMA disimpan; 14 kandidat (1–60) dievaluasi |
| Eval rilis (epoch 16) | exact 0,0%, token F1 **9,6%**, contain 6,4% |
| Benchmark-only (epoch 1) | exact 1,1%, F1 **13,2%**, contain 4,8%; chat identitas gagal |
| Benchmark-only (epoch 2) | exact 1,1%, F1 11,4%, contain 5,3%; obrolan tidak konsisten |
| Eval epoch 60 (lama) | exact 0,0%, F1 9,4%, contain 6,4% |
| Per jenis (epoch 16) | caption 3,5% · explain 13,5% · reaction 13,5% · text 3,5% · topic 12,0% |

Epoch 1 menang F1, tetapi probe awal hanya 2/14 dan jawaban "Halo, kamu
siapa?" ngawur; epoch 2 (F1 11,4%) juga tidak konsisten saat obrolan. Epoch 16
(probe 6/14) dipilih dengan filter `--min-probe 0.4`: F1 naik 9,4 → 9,6 tanpa
mengorbankan obrolan inti. Epoch 1/2 disimpan terpisah untuk benchmark, bukan
rilis. Pemilihan memakai tugas held-out yang sama dengan eval, jadi skor
kandidat terpilih sedikit optimistis.

## Struktur

```
fozan/                     logika inti
  config.py                path, token spesial, profil 1 juta parameter
  bpe.py                   algoritma BPE
  tokenizer.py             tokenizer subword
  model.py                 FozanGPT
  data.py                  parsing, split manifest, batch
  trainer.py               loop training, EMA, probe, DDP
  chat.py                  engine inference
  meme_core.py             151 contoh obrolan inti (identitas, istilah, caption)
  meme_data.py             kurasi + generator pasangan SFT/eval
  probes.py                probe held-out untuk memilih checkpoint
scripts/
  build_meme_dataset.py    unduh + kurasi dataset meme Indonesia
  prepare.py               latih vocab BPE
  pretrain.py              warm start format chat + korpus meme
  finetune.py              SFT; split manifest + probe
  train.py                 prepare + pretrain + finetune (single GPU/CPU)
  chat.py                  CLI obrolan
  package_kaggle.py        bundel proyek untuk Kaggle Dataset
tools/
  check_dataset.py         audit format, duplikat, kebocoran split, konteks
  eval_meme.py             exact match / token F1 pada tugas held-out
  compare_checkpoints.py   bandingkan checkpoint epoch, pilih F1 terbaik
  overfit_test.py          uji arsitektur: hafalkan 12 contoh
  bench_bpe.py             benchmark BPE
kaggle/                    notebook + metadata GPU T4 x2
data/datasets/meme_id.txt  data SFT (satu file, dibaca semua *.txt)
data/extra/meme_corpus.txt teks mentah untuk BPE & pretrain (bukan SFT)
data/raw/                  unduhan mentah (tidak masuk git)
data/prepared/             vocab, manifest split, eval (hasil generate)
checkpoints/               bobot rilis + kandidat epoch (hasil generate)
```

## Dataset

Dataset dibangun ulang dengan:

```bash
python scripts/build_meme_dataset.py          # unduh dari Hugging Face bila perlu
python scripts/build_meme_dataset.py --no-download   # pakai data/raw yang ada
python scripts/prepare.py                     # wajib setelah data berubah
```

Kurasi di `fozan/meme_data.py`:

1. hanya label `Non Toxic` / `Neutral` / `Netral`;
2. blokir kata kasar, seksual, kekerasan, politik, agama, dan iklan;
3. buang kalimat terpotong, tanda kutip tidak seimbang, dan target yang
   dimulai dengan ketidakpastian;
4. saring baris yang bukan meme (tanpa teks meme, template, reaksi, atau cue
   humor);
5. deduplikasi caption/pasangan;
6. split per-grup meme dengan seed 1337, lalu simpan
   `data/prepared/meme_split.json` sebagai satu sumber kebenaran.

Dari 2.687 baris mentah: 433 diblokir, 298 tidak lengkap, 4 duplikat, 71 bukan
meme, 1.282 bersih, 954 selaras, menjadi 2.357 pasangan SFT. Tugas evaluasi
hanya diambil dari grup validasi; `tools/check_dataset.py` memastikan tidak ada
grup/prompt eval yang bocor ke training.

Format SFT: blok dipisah 60 karakter `=`, dengan `GROUP:`, `USER:`, dan
`ASSISTANT:` satu baris. Jawaban boleh multi-baris di sumber; parser
menggabungkannya menjadi satu baris.

## Arsitektur

- **RoPE** — posisi tanpa parameter.
- **GQA** — 4 query head, 2 KV head.
- **SwiGLU** — 8/3 × dim.
- **RMSNorm + QK-norm** — stabil di LR 1e-3.
- **Weight tying** — embedding input = output head.
- **KV-cache** — generasi token demi token.

Profil parameter diverifikasi smoke test: `7 layer × dim 104 × vocab 1536 =
1.000.142`. Mengubah angka ini berarti mengubah identitas "1 juta parameter"
dan harus diikuti training ulang dari pretrain.

## Mulai cepat (CPU)

### Pakai checkpoint rilis

```bash
pip install -r requirements.txt huggingface_hub
hf download MrFozan/fozan-mini-meme fozan_mini_meme.pt --local-dir checkpoints
python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt
```

### Latih dari nol

```bash
pip install -r requirements.txt

python scripts/build_meme_dataset.py --no-download
python scripts/prepare.py
python tools/check_dataset.py
python tests/smoke_test.py          # 16/16 wajib lolos

python scripts/pretrain.py --device cpu --steps 100
python scripts/finetune.py --device cpu --steps 100 --no-pretrain
python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt
```

Untuk training serius di CPU, naikkan langkah/epoch; model 1 juta parameter
tetap lambat di CPU. Gunakan GPU untuk hasil rilis.

## Training Kaggle GPU T4 x2

Kaggle hanya dipakai sebagai komputasi; data tetap berasal dari Hugging Face.
Paket berisi satu `fozan-meme-src.zip` agar struktur `fozan/`, `scripts/`, dan
`data/` utuh di `/kaggle/working`. Kernel yang menghasilkan checkpoint ini:
[`fozan-mini-meme-v1-epochs-2`](https://www.kaggle.com/code/mahakammoonlight/fozan-mini-meme-v1-epochs-2).
Panduan lengkap ada di [`kaggle/README.md`](kaggle/README.md), ringkasnya:

```bash
python scripts/package_kaggle.py --username NAMA_KAGGLE
cd build/kaggle/upload && kaggle datasets create -p .
# edit kaggle/kernel-metadata.json: id + dataset_sources
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
```

Notebook `kaggle/fozan_meme_train.ipynb` menjalankan:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/pretrain.py --ddp --device cuda --amp --epochs 30 --batch 16 --block 128

python -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/finetune.py --ddp --device cuda --amp --epochs 60 --batch 16 \
  --probe-every 8 --select probe --save-epochs --epoch-dir checkpoints/epochs

python tools/compare_checkpoints.py --dir checkpoints/epochs \
  --epochs 1,2,3,4,6,8,12,16,24,32,40,48,56,60 \
  --min-probe 0.4 --metric f1 \
  --copy-best checkpoints/fozan_mini_meme_best.pt
```

`machine_shape: "NvidiaTeslaT4"` di metadata Kaggle berarti **GPU T4 x2**.
Notebook memakai `NPROC = torch.cuda.device_count()`: pada 2×T4 ia menjalankan
DDP 2 proses, sedangkan mesin 1 GPU otomatis menghilangkan `--ddp`. DDP hanya
menulis checkpoint di rank 0; EMA, evaluasi, dan probe memakai model asli tanpa
prefix `module.`. Run final memakai 2×T4, 30 epoch pretrain + 60 epoch SFT.

## Chat & evaluasi

```bash
python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt
python scripts/chat.py --question "Bikin caption meme tentang kerja lembur."
python tools/eval_meme.py --checkpoint checkpoints/fozan_mini_meme.pt --show 2
```

Chat berhenti di `<END>`/newline, memakai temperature 0.3, top-k 20, top-p
0.85, dan repetition penalty 1.25. Model tidak mengingat percakapan dan tidak
bisa melihat gambar; kirim deskripsi/teks meme sebagai teks.

## Verifikasi

```bash
python -c "import glob,py_compile; [py_compile.compile(f, doraise=True) for f in glob.glob('fozan/*.py')+glob.glob('scripts/*.py')+glob.glob('tests/*.py')+glob.glob('tools/*.py')]"
python tests/smoke_test.py
python tools/check_dataset.py
python tools/overfit_test.py      # hanya jika model.py/bpe.py berubah
```

Uji DDP di Windows (opsional, tanpa libuv):

```bash
# dua proses gloo + FileStore; di Kaggle/Linux cukup torchrun biasa
```

## Batasan & catatan

1. **Data berubah → build + `prepare.py` dulu.** Vocab dan merge BPE dihitung
   dari `data/datasets/*` + `data/extra/*`.
2. **Ubah vocab/tokenizer → checkpoint lama tidak berlaku.**
3. **Evaluasi held-out:** jangan menambah pertanyaan eval ke dataset training.
   Split memakai manifest, bukan hitung ulang dari subset SFT.
4. **Kualitas data** sudah difilter otomatis, tetapi caption/komentar sumber
   tetap punya keterbatasan; audit `data/datasets/meme_id.txt` sebelum rilis.
5. **Klaim performa** harus hasil pengukuran (`tools/eval_meme.py`,
   `tools/bench_bpe.py`), bukan perkiraan.
6. Model ini **spesialis meme**, bukan model pengetahuan umum. Untuk obrolan
   di luar meme, jawabannya akan terbatas.
7. **Pemilihan checkpoint memakai eval held-out.** Skor kandidat terpilih
   bersifat selection-optimistic; untuk klaim generalisasi, ukur pada tugas
   baru yang tidak dipakai memilih.

## Lisensi

Kode: MIT (`LICENSE`). Dataset sumber: MIT
(`wittalistiyaningrum/corpus-image-meme-indonesia`).
