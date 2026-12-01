# Fozan Mini LLM

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![GitHub](https://img.shields.io/badge/GitHub-mahakammoonlightstudio--beep-181717?logo=github)](https://github.com/mahakammoonlightstudio-beep/llm-fozan)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97-Model-ffd21e)](https://huggingface.co/MrFozan/fozan-mini)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%93%9A-Dataset-ffd21e)](https://huggingface.co/datasets/MrFozan/fozan-mini-dataset)
[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%96-Space%20Demo-ffd21e)](https://huggingface.co/spaces/MrFozan/fozan-mini-demo)
[![Release](https://img.shields.io/github/v/release/mahakammoonlightstudio-beep/llm-fozan?display_name=tag&sort=semver)](https://github.com/mahakammoonlightstudio-beep/llm-fozan/releases)

Mini-LLM yang dilatih **dari nol di CPU** (Intel i3-1215U, 8 GB, tanpa GPU)
dengan dataset percakapan bahasa Indonesia milik sendiri.

> 📦 **Bobot siap pakai:** [GitHub Releases v2.0.0](https://github.com/mahakammoonlightstudio-beep/llm-fozan/releases/tag/v2.0.0)
> — `fozan_mini.pt` (SFT), `fozan_dpo.pt`, `fozan_rl.pt`, `fozan_pretrain.pt`.
>
> 🤗 **Model:** [MrFozan/fozan-mini](https://huggingface.co/MrFozan/fozan-mini)
> · 📚 **Dataset:** [MrFozan/fozan-mini-dataset](https://huggingface.co/datasets/MrFozan/fozan-mini-dataset)
> · 🚀 **Demo:** [fozan-mini-demo](https://huggingface.co/spaces/MrFozan/fozan-mini-demo).

- **735.232 parameter**, 4 layer, dim 128, konteks 384 karakter
- Arsitektur custom untuk CPU: **RoPE + GQA + SwiGLU + RMSNorm + QK-norm**
- **225 contoh** — 186 percakapan (13 kategori) + 39 entri kamus mini,
  pipeline 2 tahap: pretraining → instruction fine-tuning
- Fokus: **percakapan umum dulu** (sapaan, identitas, batasan, etika, empati,
  klarifikasi, terjemahan, ringkasan, penjelasan, menulis, sopan santun)

> 📋 Riwayat & rencana: [ROADMAP.md](ROADMAP.md)
> 🔍 **Kenapa hasil training v1 ngawur?** [docs/DIAGNOSIS.md](docs/DIAGNOSIS.md)
> — 6 bug yang membuat 29% dataset tidak pernah dilatih.

> ⚠️ **Checkpoint v1 tidak kompatibel** dengan arsitektur ini (dulu pakai
> tabel posisi, sekarang RoPE). File lama ada di `checkpoints/legacy/`.
> Latih ulang sekali dengan pipeline di bawah.

---

## Struktur folder

```
llm-fozan/
├── app.py                    demo web Gradio (opsional, butuh PRO di HF)
├── space_static/             demo statis: HTML/CSS/JS, model di browser
├── HF_CARD.md                model card untuk repo Hugging Face
├── LICENSE                   MIT
├── CITATION.cff              metadata sitasi
├── fozan/                    paket inti — semua logika ada di sini
│   ├── config.py             path, vocab, konfigurasi model (satu sumber)
│   ├── tokenizer.py          char-level + token spesial sungguhan
│   ├── model.py              FozanGPT (RoPE, GQA, SwiGLU, RMSNorm)
│   ├── data.py               parsing dataset, split, batch
│   ├── trainer.py            loop training, best-checkpoint, plan langkah
│   ├── dpo.py                preference tuning (DPO): pasangan + loss
│   ├── reward.py             reward rubric untuk RL berbasis reward
│   ├── chat.py               engine inference (dipakai chat/evaluate/app)
│   └── console.py            paksa stdout UTF-8 (Windows)
├── scripts/                  yang dijalankan dari terminal
│   ├── prepare.py            dataset -> vocab
│   ├── pretrain.py           Tahap 3 (opsional)
│   ├── finetune.py           Tahap 4 (penentu perilaku)
│   ├── evaluate.py           Tahap 5 (per kategori percakapan)
│   ├── preference.py         Tahap 5b (opsional) — preference tuning DPO
│   ├── reinforce.py          Tahap 5c (opsional) — RL berbasis reward (RAFT)
│   ├── build_hf_repo.py      siapkan folder upload Hugging Face Models
│   ├── build_hf_dataset.py   siapkan folder upload Hugging Face Datasets
│   ├── build_hf_space.py     siapkan folder upload Space Gradio (PRO)
│   ├── build_hf_static_space.py  siapkan Space statis (gratis)
│   ├── chat.py               Tahap 6
│   └── train.py              pretrain + finetune sekaligus
├── data/
│   ├── datasets/             yang DIBACA: conversation.txt + kamus.txt (225 contoh)
│   ├── disabled/             yang DISISIHKAN: mathematics.txt (56 contoh)
│   └── prepared/             vocab.json (hasil prepare.py)
├── tools/check_dataset.py    periksa duplikat/panjang/karakter sebelum training
├── tests/smoke_test.py       14 tes tanpa training
├── docs/DIAGNOSIS.md         analisis hasil training v1
└── checkpoints/              fozan_pretrain.pt, fozan_mini.pt
    └── legacy/               kode & checkpoint v1 (tidak dipakai)
```

Prinsipnya: **`fozan/` = logika, `scripts/` = pintu masuk, `data/` = data.**
Tidak ada dua implementasi berbeda untuk hal yang sama.

## Pipeline

```cmd
python scripts/prepare.py     :: Tahap 0 — dataset -> vocab (sekali / saat data berubah)
python scripts/pretrain.py    :: Tahap 3 — warm start bahasa (opsional)
python scripts/finetune.py    :: Tahap 4 — SFT: ajar format percakapan -> checkpoints/fozan_mini.pt
python scripts/preference.py  :: Tahap 5b (ops) — preference tuning DPO -> checkpoints/fozan_dpo.pt
python scripts/reinforce.py   :: Tahap 5c (ops) — RL berbasis reward -> checkpoints/fozan_rl.pt
python scripts/evaluate.py    :: Tahap 5 — skor per kategori, hafalan vs kemampuan baru
python scripts/chat.py        :: Tahap 6 — ngobrol
```

Versi satu perintah: `python scripts/train.py`.
Periksa data & kode dulu (tanpa training):

```cmd
python tools/check_dataset.py
python tests/smoke_test.py
```

## Dataset

| Folder | File | Isi | Contoh |
|---|---|---|---|
| `data/datasets/` | `conversation.txt` | sapaan, identitas, kemampuan, batasan, keamanan, empati, klarifikasi, terjemahan, ringkasan, penjelasan, menulis, sopan santun, obrolan | **186** |
| `data/datasets/` | `kamus.txt` | definisi kata umum, 5 pola tanya bervariasi + pola jujur "tidak tahu" untuk kata langka | **39** |
| `data/disabled/` | `kamus_mentah.txt` | daftar 29.923 kata KBBI tanpa definisi (sumber kurasi, tidak dilatih) | — |
| `data/disabled/` | `mathematics.txt` | aritmetika, pecahan, aljabar, geometri, statistika, logika, soal cerita | 56 (tidak dipakai) |

**Tentang `kamus.txt` (v2):** daftar kata mentah tidak memberi pasangan
USER/ASSISTANT apa pun, jadi diambil 39 kata paling umum yang definisinya
bisa ditulis yakin dalam satu kalimat pendek. Pelajaran v1: 79 entri dengan
dua pola kaku membuat template "X adalah/artinya" bocor ke semua kategori.
v2 memakai 5 pola tanya dan hanya ~1/4 jawaban yang mengulang kata X di
awal. Rasio dijaga 4,8 : 1 (percakapan : kamus) supaya gaya percakapan
tetap dominan.

**Kenapa matematika disisihkan:** sebelumnya matematika lebih banyak daripada
percakapan (56 vs 30), sehingga pertanyaan apa pun dijawab dengan pola
matematika. Sekarang model hanya belajar satu gaya jawaban percakapan, dan
evaluasi jadi mudah dibaca.

Mengaktifkan lagi:

```cmd
move data\disabled\mathematics.txt data\datasets\mathematics.txt
python scripts/prepare.py
```

Setelah itu vocab dihitung ulang dan jumlah langkah **naik otomatis**.
Saran: jaga rasio minimal 2 contoh percakapan untuk 1 contoh matematika.

Menambah percakapan: tambahkan blok baru di `data/datasets/conversation.txt`
(format `USER:` / `ASSISTANT:` dipisah garis `=` 60 karakter), lalu jalankan
`python scripts/prepare.py`. Tidak perlu mengubah kode apa pun.

## Arsitektur

| Komponen | v1 (lama) | Sekarang | Alasan |
|---|---|---|---|
| Posisi | tabel learned 384 baris | **RoPE** | 0 parameter posisi, tidak ada tabel yang bisa salah ukuran (dulu perlu `fix_ckpt.py` gara-gara ini) |
| Attention | 4 head penuh | **GQA** 4 query / 2 KV | KV-cache separuh, decode lebih hemat |
| MLP | Linear 4× + GELU | **SwiGLU** 8/3× | kualitas per parameter lebih baik |
| Normalisasi | LayerNorm | **RMSNorm** + QK-norm | stabil di lr 1e-3, tanpa spike |
| Init | N(0, 0.02) | residual di-scale menurut depth | tidak ada lonjakan loss di awal |
| Bias | ada | **tidak ada** | lebih sedikit parameter |
| Output | weight tying | weight tying | tetap |

Parameter: **735.232** (turun 13,5% dari 849.792 pada arsitektur v1) dengan
komponen yang lebih baik.

### Kecepatan (diukur, bukan diklaim)

Diukur bergantian di mesin ini, bobot acak, 9 putaran, urutan ABBA:

| Metrik | Hasil |
|---|---|
| Parameter | 849.792 → **735.232** (−13,5%) |
| Forward (4 × 256) | rasio median **0,97×** (rentang 0,78–1,31) → **setara** |
| Decode per token | rasio median **0,94×** (rentang 0,64–1,36) → **setara** |
| Langkah training (8 × 192) | rasio median **0,96×** (rentang 0,53–1,58) → **setara** |
| KV-cache vs hitung ulang | **1,0–1,7× lebih cepat** (muncul tiap kali `tests/smoke_test.py` dijalankan) |

Catatan jujur: waktu absolut di laptop ini berubah sampai 10× antar sesi
(power/thermal), jadi klaim "lebih cepat" untuk forward/training **tidak bisa
dipertahankan** — hasilnya setara. Yang benar-benar menghemat waktu pipeline
bukan blok arsitektur, tapi menghilangkan pekerjaan berulang: dulu contoh
di-encode ulang tiap langkah (±12.000×), batch dipadding ke 192 penuh, dan
konteks tiap token dihitung ulang saat generate. Sekarang: encode sekali,
dynamic padding, KV-cache.

## Kenapa training v1 hasilnya jelek

Ringkas (angka & bukti: [docs/DIAGNOSIS.md](docs/DIAGNOSIS.md)):

1. **29% dataset dibuang** karena > 192 karakter — termasuk "Siapa kamu?",
   "Apakah kamu selalu benar?", dan "Bagaimana cara membobol akun orang?".
   Itu tepat pertanyaan yang FAIL di `evaluate.py` v1.
2. **Checkpoint yang disimpan adalah yang terburuk** (val 2,42), padahal
   terbaiknya 1,13 di step 100.
3. **Vocab pretrain tidak punya `<` `>`**, sehingga marker `<USER>` rusak.
4. **Dua split validasi berbeda** dan val hanya 6–8 contoh efektif.
5. **154 epoch di 78 contoh** → hafalan murni (train 0,01 / val 2,42).
6. **Semua pertanyaan uji ada di dataset**, jadi "PASS" = hafalan.

## Jumlah langkah: sekarang otomatis

Tidak perlu menebak `--steps` lagi:

| Script | Default | Arti |
|---|---|---|
| `finetune.py` | `--epochs 60 --lr 1e-3`, `--batch 12` | 60 putaran penuh data → **1020 langkah** (17 langkah/epoch) |
| `pretrain.py` | `--epochs 40`, `--batch 12` | 40 putaran korpus → **280 langkah** (7 langkah/epoch) |

Saat dataset ditambah, jumlah langkah naik sendiri. Log akan selalu menyebut
angkanya:

```
[Finetune] 800 langkah (otomatis = 40 epoch x 20 langkah/epoch) | validasi 3 batch / 32 contoh tiap epoch
```

Mau manual? `--steps 800`. Mau lebih lama? `--epochs 60`.

**Kenapa tidak ada early stopping yang menyimpan "val terbaik"?** Dulu ada,
dan itu justru merusak hasil: di 22 contoh validasi, val loss naik sejak
epoch pertama begitu model mulai menghafal. Log v2 berhenti di step 63 dari
630 — model baru 3 epoch dilatih, dan jawabannya ngawur. Sekarang:

* training selalu menyelesaikan jadwal LR (warmup + cosine ke ~0),
* validasi tiap epoch memakai **semua** contoh val (bukan sampel acak),
* **probe generasi** (8 pertanyaan held-out, greedy) dijalankan berkala, dan
  default-nya **checkpoint dipilih dari skor probe**, bukan dari val loss,
* `*best` hanya informasi; `--select final` / `--select best` masih tersedia,
* `--patience N` tetap tersedia sebagai rem darurat, default mati.

Probe ada di `fozan/probes.py` dan sengaja tidak ada di dataset maupun di
`TESTS` evaluasi: kalau probe diambil dari data latih, skornya cuma mengukur
hafalan; kalau diambil dari set evaluasi, pemilihan checkpoint jadi bocor.
Jawaban probe dihasilkan greedy, jadi skornya deterministik.

## Cara membaca log

```
[Finetune] muat pretraining: checkpoints/fozan_pretrain.pt (val 1.657)
[Finetune] 225 contoh | train 198 / val 27 | token/contoh rata-rata 91 (max 185)
[Finetune] konteks 384 | semua contoh muat: ya
[Finetune] 1020 langkah (otomatis = 60 epoch x 17 langkah/epoch) | validasi 3 batch / 27 contoh tiap epoch
[Finetune] probe: 8 pertanyaan held-out (greedy) tiap 4 epoch -> pilih checkpoint
[Finetune] val awal (sebelum training): 1.7690
[Finetune] probe awal: 0/8 (0%) | "Siapa nama kamu?" -> "Aku tidak berjaman selah menganya."
[Finetune] epoch   1 | step   17/1020 | train 1.5588 | val 1.7674  *best | 2.8 steps/s | ETA 353s
[Finetune] probe   8 | 1/8 (12%) | "Siapa nama kamu?" -> "Aku tidak bisa menginya."
[Finetune] epoch  52 | step  884/1020 | train 0.0227 | val 2.9433 | 1.5 steps/s | ETA 91s
[Finetune] probe  52 | 3/8 (38%) | "Siapa nama kamu?" -> "Selamat pagi, bagi mana. Semoga hal membat menenghadar."
[Finetune] epoch  60 | step 1020/1020 | train 0.0194 | val 3.0304 | 1.6 steps/s | ETA 0s
[Finetune] selesai 647.5s -> checkpoints/fozan_mini.pt
[Finetune] disimpan: EMA probe epoch 52 (val 2.9433, probe 38%)
```

* `train` = rata-rata loss satu epoch penuh (bukan satu batch). Dengan
  peak LR 1e-3, train loss wajar turun sampai ~0.02 (hafalan penuh);
  di peak LR 2e-4 dia mentok ~0.42 dan skor evaluasi ikut rendah.
* `*best` = val terendah sejauh ini. **Bukan** yang otomatis disimpan.
* `probe` = berapa dari 8 pertanyaan held-out yang jawabannya mengandung kata
  kunci yang diharapkan. Ini yang dipakai memilih checkpoint.
* `disimpan:` menyebut bobot yang benar-benar masuk checkpoint.
* `semua contoh muat: ya` = jaminan tidak ada contoh yang hilang.

## Post-training 3 tahap (SFT → Preference → RL)

Sesuai praktik industri, pelatihan perilaku Fozan sekarang dibagi tiga tahap
yang masing-masing punya file sendiri. Versi CPU-jujur, bukan tiruan nama:

| Tahap | File | Apa yang dilakukan | Output |
|---|---|---|---|
| **SFT** | `scripts/finetune.py` | Supervised fine-tuning: pasangan input-output berkualitas, loss hanya di token jawaban | `fozan_mini.pt` |
| **Preference (DPO)** | `scripts/preference.py` | Pasangan (dipilih, ditolak): jawaban asli vs jawaban contoh lain yang tidak nyambung. Loss DPO memperbesar margin preferensi relatif ke model referensi beku | `fozan_dpo.pt` |
| **RL berbasis reward** | `scripts/reinforce.py` | Model menyampling K jawaban per pertanyaan, reward rubric (`fozan/reward.py`) menilai, hanya yang lolos threshold dilatih ulang (gaya RAFT/rejection sampling) | `fozan_rl.pt` |

Catatan jujur skala: DPO di sini memakai pasangan otomatis (bukan penilaian
manusia ala RLHF penuh), dan RL-nya rejection sampling (bukan PPO — itu
butuh rollout paralel + critic + GPU). Keduanya tetap mengikuti prinsip
tahapannya: SFT mengajari FORMAT, preference mengajari PRIORITAS, reward
mengajari KUALITAS. Semua checkpoint terpisah, jadi bisa dibandingkan:

```cmd
python scripts/evaluate.py --ckpt checkpoints/fozan_mini.pt
python scripts/evaluate.py --ckpt checkpoints/fozan_dpo.pt
python scripts/evaluate.py --ckpt checkpoints/fozan_rl.pt
```

**Hasil terukur (run aktual di mesin ini, evaluator 43 uji):**

| Checkpoint | Hafalan | Kemampuan baru | Catatan |
|---|---|---|---|
| SFT (lr 1e-3) | **20/21** | **7/22** | fondasi; empati/klarifikasi/sopan/penjelasan 100% |
| DPO | 17/21 | 5/22 | margin +7.25, acc 100% — tapi over-DPO: probe turun 3/8→1/8, sedikit reges ke bawah |
| RL (RAFT) | 20/21 | 6/22 | menambah keamanan 33→67% & menstabilkan empati/klarifikasi |

Pelajaran terukur dari pipeline ini:

1. **LR adalah penentu utama SFT.** Peak LR 2e-4 → train loss mentok 0.42,
   hafalan 5-7/21. Peak LR 1e-3 (yang memang didesain stabil di arsitektur
   ini) → train loss 0.02, hafalan 20/21. `overfit_test.py` yang membuktikan
   arsitektur sehat itulah yang menunjuk jadwal LR sebagai penyebabnya.
2. **DPO mudah over.** 300 langkah cukup menaikkan margin sampai +7 — lebih
   jauh hanya membuat model kaku. Gunakan `--epochs 4 --lr 3e-5` kalau ingin
   lebih lembut, dan selalu bandingkan dengan checkpoint SFT sebelum memilih.
3. **RAFT nyaris bebas risiko** karena hanya melatih dari output model sendiri
   yang skor reward-nya tinggi — paling aman di antara ketiganya.

## Evaluasi: mudah dibaca per kategori

`scripts/evaluate.py` menguji 43 pertanyaan dalam 13 kategori. Setiap uji
otomatis diberi label:

* `[HAFAL]` — pertanyaannya ada di dataset (PASS = menghafal),
* `[BARU]` — pertanyaannya tidak ada (PASS = benar-benar bisa).

Ditambah tiga bagian yang tidak bisa dibohongi:

* **Kesehatan output** — jawaban kosong, jawaban < 3 karakter, marker bocor
  (`USER`/`ASST`/`END` di jawaban, harus 0), jawaban yang mengulang pertanyaan.
* **Konsistensi** — pertanyaan sama ditanya 3× (sampling): semuanya harus
  menyebut Fozan dan tetap sehat; decode greedy diuji dua kali untuk
  memastikan engine-nya deterministik.
* **Perplexity** — pada split validasi yang sama dengan training, dihitung
  hanya di token jawaban.

Contoh ringkasan (dari run aktual dengan LR 1e-3):

```
  empati       4/4  100%  ####################
  klarifikasi  4/4  100%  ####################
  sapaan       2/4   50%  ##########
  terjemahan   1/3   33%  #######
  ...
Hafalan 20/21 | Kemampuan baru 7/22
```

Angka `[BARU]` adalah satu-satunya ukuran "model ini pintar atau tidak".

## Perintah lengkap

**`scripts/prepare.py`**
```cmd
python scripts/prepare.py
```

**`scripts/pretrain.py`** (opsional pada dataset sekecil ini)
```cmd
python scripts/pretrain.py
python scripts/pretrain.py --epochs 80
python scripts/pretrain.py --steps 400 --threads 4
```

**`scripts/finetune.py`** (SFT — default lr sekarang 1e-3, terukur paling baik)
```cmd
python scripts/finetune.py
python scripts/finetune.py --epochs 60
python scripts/finetune.py --steps 800        :: manual
python scripts/finetune.py --lr 5e-4          :: peak LR lebih lembut
python scripts/finetune.py --no-pretrain
python scripts/finetune.py --select probe     :: pilih dari skor jawaban (default)
python scripts/finetune.py --select final     :: EMA di akhir jadwal
python scripts/finetune.py --probe-every 4    :: probe lebih sering (0 = mati)
python scripts/finetune.py --patience 8       :: rem darurat (default 0 = mati)
```

**`scripts/preference.py`** (Tahap 5b — DPO; jangan sampai probe memburuk)
```cmd
python scripts/preference.py
python scripts/preference.py --epochs 4 --lr 3e-5   :: lebih lembut (disarankan)
python scripts/preference.py --beta 0.1 --max-pairs 120
```

**`scripts/reinforce.py`** (Tahap 5c — RL berbasis reward, gaya RAFT)
```cmd
python scripts/reinforce.py
python scripts/reinforce.py --ckpt checkpoints/fozan_dpo.pt
python scripts/reinforce.py --prompts 96 --samples 5 --threshold 1.5
```

**`scripts/evaluate.py`**
```cmd
python scripts/evaluate.py
python scripts/evaluate.py --temp 0.2 --samples 3
```

**`scripts/chat.py`**
```cmd
python scripts/chat.py                          :: interaktif
python scripts/chat.py "Halo, Fozan!"           :: sekali jalan
python scripts/chat.py --greedy                :: selalu token paling mungkin
python scripts/chat.py "Siapa kamu?" --temp 0.5 --topk 40
python scripts/chat.py --int8                   :: quantisasi INT8
python scripts/chat.py --topk 20 --topp 0.85 --rep 1.25   :: default
```

**`scripts/train.py`**
```cmd
python scripts/train.py
python scripts/train.py --prepare --finetune-steps 600
python scripts/train.py --skip-pretrain
```

**Periksa tanpa training**
```cmd
python tools/check_dataset.py
python tests/smoke_test.py
python tools/overfit_test.py   :: hafalkan 12 contoh (bobot acak, tidak menyentuh checkpoint)
python -m py_compile fozan/*.py scripts/*.py tests/*.py tools/*.py app.py
```

`overfit_test.py` adalah uji arsitektur: kalau model tidak bisa menghafal 12
contoh (loss < 0.2, jawaban persis), itu tanda bug di mask/posisi/tokenizer —
bukan kurang data. Kalau PASS, arsitektur sehat dan masalahnya ada di jumlah
contoh atau lama training.

## Kalau hasilnya masih belum bagus

1. `python scripts/evaluate.py`, lihat tabel per kategori.
2. Kategori `[HAFAL]` rendah → jalankan `python tools/overfit_test.py` dulu.
   Kalau PASS, arsitektur sehat: cek log "semua contoh muat: ya" dan apakah
   training menyelesaikan 40 epoch. Coba `--epochs 60`.
3. Kategori `[BARU]` rendah tapi `[HAFAL]` tinggi → **tambah variasi contoh**,
   bukan menambah langkah. Model 735 ribu parameter tidak bisa menebak
   jawaban untuk pertanyaan yang tak pernah mirip di data.
4. `val` naik sementara `train` turun → overfit normal di data sekecil ini;
   bobot yang disimpan tetap EMA final. Kalau jawaban mulai mengulang persis
   data, tambah variasi contoh — bukan menaikkan epoch.

## 🌐 Hugging Face

Model, dataset, dan demo tersedia di Hugging Face:

| Item | Link | Status |
|---|---|---|
| 🤗 Model | https://huggingface.co/MrFozan/fozan-mini | publik — Safetensors, config, chat template |
| 📚 Dataset | https://huggingface.co/datasets/MrFozan/fozan-mini-dataset | publik — 198 train / 27 validation |
| 🚀 Space demo | https://huggingface.co/spaces/MrFozan/fozan-mini-demo | live — statis, model berjalan di browser |

Demo langsung: **https://mrfozan-fozan-mini-demo.static.hf.space**

Model card siap pakai ada di [`HF_CARD.md`](HF_CARD.md). Empat skrip
menyiapkan folder upload yang tidak ikut di-commit ke GitHub:

```cmd
python scripts/build_hf_repo.py
python scripts/build_hf_dataset.py
python scripts/build_hf_space.py
python scripts/build_hf_static_space.py
```

Upload model:

```cmd
hf auth login
hf upload MrFozan/fozan-mini hf_repo --repo-type model
```

Upload dataset:

```cmd
hf upload MrFozan/fozan-mini-dataset hf_dataset --repo-type dataset
```

### Demo statis (utama)

Folder `hf_space_static/` berisi HTML/CSS/JS + `model.safetensors` (2,9 MB).
Seluruh inferensi — tokenizer, RoPE, GQA, SwiGLU, dan sampling — berjalan
di browser pengunjung, jadi Space tetap gratis tanpa server:

```cmd
python scripts/build_hf_static_space.py
hf repo create MrFozan/fozan-mini-demo --type space --sdk static
hf upload MrFozan/fozan-mini-demo hf_space_static --repo-type space
```

### Space Gradio (opsional, butuh PRO)

Folder `hf_space/` berisi `app.py`, `requirements.txt`, `fozan/`,
`data/prepared/`, dan `checkpoints/fozan_mini.pt`. Demo Gradio sudah diuji
lokal, tetapi Hugging Face mewajibkan langganan **PRO** untuk hosting Space
Gradio/Docker di perangkat `cpu-basic` gratis:

```cmd
python scripts/build_hf_space.py
hf upload MrFozan/fozan-mini-demo-gradio hf_space --repo-type space
```

## 🤝 Dukung perkembangan Fozan

Fozan dikembangkan sendirian di laptop biasa dan dirilis open source
(MIT). Kalau proyek ini berguna, dukunganmu membantu biaya perangkat,
listrik, dan waktu pengembangan:

| Platform | Link |
|---|---|
| 🇮🇩 **Saweria** | https://saweria.co/MahakamMoonStudio |
| 🌍 **PayPal** | https://www.paypal.com/paypalme/mrfozan |
| 🎁 **Sociabuzz** | https://sociabuzz.com/mahakam_moonlight_studio/tribe |

Tidak ada fitur yang dikunci: semua kode dan bobot model tetap gratis
untuk siapa saja di bawah lisensi MIT.
