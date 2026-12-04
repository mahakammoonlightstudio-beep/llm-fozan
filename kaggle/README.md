# Training Kaggle — GPU T4 x2

Notebook `fozan_meme_train.ipynb` menjalankan seluruh pipeline di Kaggle:
bangun dataset → BPE → pretrain DDP 2 GPU → finetune DDP 2 GPU → evaluasi
held-out → chat contoh → zip checkpoint.

Run final: [`mahakammoonlight/fozan-mini-meme-v1-epochs-2`](https://www.kaggle.com/code/mahakammoonlight/fozan-mini-meme-v1-epochs-2)
(2× Tesla T4, selesai 4 Des 2026). Semua 60 checkpoint EMA disimpan, 14
kandidat dibandingkan pada 187 tugas held-out. Epoch 1 F1 13,2% tetapi chat
identitas rusak; epoch 16 (probe 6/14) dipilih: exact 0,0%, F1 9,6%, contain
6,4%. Checkpoint rilis di `checkpoints/fozan_mini_meme.pt`; epoch 1 tersedia
sebagai `checkpoints/epochs/fozan_mini_meme_epoch001.pt` (salinan lokal:
`fozan_mini_meme_evalbest_epoch1.pt`) untuk benchmark.

Kaggle **hanya** dipakai untuk komputasi. Sumber data tetap Hugging Face
(`wittalistiyaningrum/corpus-image-meme-indonesia`, MIT) dan dibangun ulang
oleh `scripts/build_meme_dataset.py`.

## 1. Bundel kode + data

Dari root proyek:

```bash
python scripts/build_meme_dataset.py --no-download
python scripts/package_kaggle.py --username NAMA_KAGGLE
cd build/kaggle/upload
kaggle datasets create -p .
```

Dataset dibuat **private** secara default oleh Kaggle CLI. Kalau dataset sudah
ada, unggah versi baru:

```bash
kaggle datasets version -p . -m "update"
```

## 2. Sesuaikan metadata kernel

Edit `kaggle/kernel-metadata.json`:

- `id`: `NAMA_KAGGLE/fozan-mini-meme-v1-epochs-2` (atau slug baru milikmu)
- `dataset_sources`: `["NAMA_KAGGLE/fozan-meme-src"]`

`machine_shape` sudah diisi `NvidiaTeslaT4`, yang di Kaggle CLI berarti
**GPU T4 x2** (30 GB total VRAM). `enable_internet: true` hanya dibutuhkan
kalau CSV mentah tidak ikut terunggah dan notebook harus mengunduh ulang.

## 3. Push dan pantau

```bash
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
kaggle kernels status NAMA_KAGGLE/fozan-mini-meme-v1-epochs-2
kaggle kernels output NAMA_KAGGLE/fozan-mini-meme-v1-epochs-2 -p build/kaggle/output
```

Kalau ingin menyimpan versi tanpa langsung menjalankan:

```bash
kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4 --no-run
```

## 4. Yang dihasilkan

Di `/kaggle/working/llm-fozan/checkpoints/`:

- `fozan_meme_pretrain.pt` — warm start format chat + korpus meme
- `fozan_mini_meme.pt` — checkpoint rilis (epoch 16, dipilih dari eval)
- `fozan_mini_meme_best.pt` — salinan kandidat terbaik hasil perbandingan
- `fozan_mini_meme_final.pt` — checkpoint EMA epoch 60 (pembanding)
- `fozan_mini_meme_evalbest_epoch1.pt` — F1 tertinggi, tapi chat identitas gagal
- `epochs/fozan_mini_meme_epochNNN.pt` — checkpoint EMA setiap epoch
- `fozan_mini_meme_v1.zip` — arsip checkpoint untuk diunduh

Setelah diunduh, chat lokal:

```bash
python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt
python tools/eval_meme.py --checkpoint checkpoints/fozan_mini_meme.pt --show 2
```

## Catatan

- Notebook menyalin dataset dari `/kaggle/input/...` ke `/kaggle/working/...`
  karena folder input Kaggle read-only.
- Finetune memakai `--save-epochs --epoch-dir checkpoints/epochs`; setelah itu
  `tools/compare_checkpoints.py --min-probe 0.4` memilih kandidat. Filter probe
  penting: epoch 1 bisa menang F1 tetapi jawaban obrolannya rusak.
- Notebook menghitung `NPROC = torch.cuda.device_count()` lalu memakai
  `torchrun --nproc_per_node=NPROC`. `--ddp` hanya ditambahkan jika `NPROC > 1`,
  karena `setup_distributed` menolak `WORLD_SIZE=1`; mesin 1 GPU berjalan tanpa
  DDP. Run final memakai 2×T4 (DDP 2 proses, AMP fp16).
- Model 1 juta parameter memang kecil; DDP tetap dipakai agar kedua T4
  berkontribusi dan jalur kode sama dengan training multi-GPU.
- Kalau Kaggle mengubah kuota/accelerator, `machine_shape: NvidiaTeslaT4`
  tetap merupakan identifier GPU T4 x2 saat dokumen ini ditulis.
- Sesi GPU Kaggle bisa macet di `QUEUED` jika beberapa versi kernel menumpuk
  (maksimal 2 sesi batch). Hapus kernel yang macet sebelum push ulang; satu
  kernel yang baru langsung mendapat mesin pada run ini.
