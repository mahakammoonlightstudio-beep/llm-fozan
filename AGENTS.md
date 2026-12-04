# AGENTS.md — panduan untuk AI agent

> Dokumen ini untuk AI coding agent yang melanjutkan proyek. Baca sebelum
> mengubah kode: beberapa aturan lahir dari bug nyata di versi sebelumnya.

## 1. Apa ini

**Fozan-mini-meme v1.0** — mini-LLM 1.000.142 parameter yang dilatih dari nol
untuk domain meme Indonesia: obrolan, penjelasan meme, caption, reaksi, dan
istilah slang. Arsitektur decoder Transformer (`fozan/model.py`, kelas
`FozanGPT`) + tokenizer BPE subword + pipeline
`build → prepare → pretrain → finetune`.

Model sengaja **spesialis meme**, bukan asisten serba tahu. Tidak ada
vision, internet, atau memori percakapan. Bobot hasil training tidak disertakan
di repo; latih di CPU (uji) atau Kaggle GPU T4 x2 (rilis).

## 2. Peta proyek

```
fozan/            logika inti: config, bpe, tokenizer, model, data,
                  trainer, chat, probes, meme_core, meme_data, console
scripts/          CLI: build_meme_dataset, prepare, pretrain, finetune,
                  train, chat, package_kaggle
data/datasets/    data SFT (semua *.txt dibaca; meme_id.txt = dataset utama)
data/extra/       teks tambahan: hanya BPE & pretrain, tidak masuk SFT
data/raw/         unduhan mentah (tidak masuk git)
data/prepared/    vocab.json, meme_split.json, meme_eval.jsonl (generate)
checkpoints/      fozan_meme_pretrain.pt, fozan_mini_meme.pt (generate)
tools/            check_dataset, eval_meme, overfit_test, bench_bpe
kaggle/           notebook + metadata GPU T4 x2 + panduan CLI
tests/smoke_test.py   16 tes tanpa training — wajib hijau
```

## 3. Konvensi & jebakan (PENTING)

1. **Data berubah → bangun ulang + `prepare.py` dulu.**
   `python scripts/build_meme_dataset.py` lalu `python scripts/prepare.py`.
   Vocab dan merge BPE dihitung dari `data/datasets/*` + `data/extra/*`.
2. **Ubah ukuran vocab / tokenizer → model lama TIDAK berlaku.** Latih ulang
   dari pretrain. Checkpoint menyimpan arch (`fozan-gpt-v3-bpe`) dan vocab;
   loader menolak checkpoint asing dengan pesan jelas.
3. **Parser dataset (`fozan/data.py`):** jawaban BOLEH multi-baris di file
   `.txt`; parser menggabungkannya jadi satu baris. Jangan kembalikan regex
   ke `re.M` + `$` — pola itu memotong jawaban multi-baris diam-diam.
4. **Split harus lewat manifest.** `build_meme_dataset.py` menulis
   `data/prepared/meme_split.json`; `finetune.py` membacanya. Jangan hitung
   ulang split dari subset SFT — himpunan grupnya berbeda dan eval bisa bocor
   ke training (bug yang ditemukan di audit v1).
5. **`fozan/bpe.py` adalah implementasi inti.** Pre-tokenisasi menjaga batas
   kata; merge tidak menyeberang pre-token. Setelah mengubahnya, jalankan
   smoke test dan bandingkan kompresi via `tools/bench_bpe.py`.
6. **Token spesial id 0..4 tetap** (`<PAD> <USER> <ASST> <END> <UNK>`).
   `<UNK>` untuk karakter di luar vocab — jangan dibuang diam-diam.
7. **Probe & eval harus held-out.** `fozan/probes.py` dipakai finetune untuk
   memilih checkpoint; `data/prepared/meme_eval.jsonl` tidak boleh masuk SFT.
   `tools/check_dataset.py` memeriksa kebocoran grup dan prompt train.
8. **Kontrak model:** `forward(past=kv)` hanya valid untuk decode SATU token
   (`is_causal=False`). Untuk T>1 setelah `past`, causal+offset tidak
   diekspresikan — lihat catatan di `fozan/model.py` + smoke test 11.
9. **DDP dua GPU:** jalankan lewat
   `python -m torch.distributed.run --standalone --nproc_per_node=2 ...
   --ddp --device cuda --amp`. Hanya rank 0 yang menyimpan checkpoint.
   Di Windows tanpa libuv, uji lokal memakai `FOZAN_DDP_INIT=file:///...`
   dan dua proses manual; di Kaggle/Linux pakai `env://` biasa.
10. **Windows shell:** cmd tidak meng-expansion glob — pakai
    `python -c "import glob,py_compile; ..."` untuk compile banyak file.
    Semua script CLI memanggil `fozan.console.enable_utf8()`.
11. **Hasil generate tidak masuk git:** `checkpoints/*.pt`, `data/raw/`,
    `data/prepared/`, `build/`, file `*.log`.
12. **Klaim performa harus hasil pengukuran**, dan laporkan rasio (waktu
    absolut berubah antar sesi karena thermal/power).

## 4. Verifikasi setelah mengubah apa pun

```cmd
python -c "import glob,py_compile; [py_compile.compile(f, doraise=True) for f in glob.glob('fozan/*.py')+glob.glob('scripts/*.py')+glob.glob('tests/*.py')+glob.glob('tools/*.py')]"
python tests/smoke_test.py        :: 16/16 wajib lolos
python tools/check_dataset.py     :: format, duplikat, split, konteks
python tools/overfit_test.py      :: uji arsitektur (hanya jika model.py/bpe.py berubah)
```

## 5. Perintah pipeline

```cmd
python scripts/build_meme_dataset.py --no-download  :: kurasi ulang
python scripts/prepare.py                            :: latih BPE (wajib)
python scripts/pretrain.py                           :: warm start
python scripts/finetune.py                           :: SFT; probe memilih checkpoint
python scripts/train.py                              :: ketiganya (single GPU/CPU)
python scripts/chat.py                               :: obrolan
python tools/eval_meme.py                            :: evaluasi held-out
```

Kaggle GPU T4 x2 (lihat `kaggle/README.md`):

```bash
python scripts/package_kaggle.py --username NAMA_KAGGLE
cd build/kaggle/upload && kaggle datasets create -p .
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
```

Pakai `--threads N` untuk membatasi core; default = semua core − 1.
Untuk DDP CPU lokal, pakai `--threads 1` per proses.

## 6. Lingkungan

- Windows 11, Python 3.11+, PyTorch CPU (diuji 2.12.0+cpu).
- Kaggle: Linux, PyTorch CUDA, GPU T4 x2 (`machine_shape: NvidiaTeslaT4`).
- Semua path di `fozan/config.py` relatif terhadap root proyek.
- Model default: 7 layer, dim 104, konteks 256, vocab BPE 1536,
  total 1.000.142 parameter.
