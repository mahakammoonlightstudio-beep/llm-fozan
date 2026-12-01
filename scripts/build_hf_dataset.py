"""
scripts/build_hf_dataset.py — ekspor dataset Fozan ke format Hugging Face.

Menghasilkan folder `hf_dataset/`:

    README.md                  dataset card + konfigurasi split
    data/all.jsonl             semua 225 contoh
    data/train.jsonl           198 contoh (split training)
    data/validation.jsonl      27 contoh (split validasi)
    raw/conversation.txt       sumber asli
    raw/kamus.txt              sumber asli

Format tiap baris JSONL:

    {
      "id": "conversation-001",
      "source": "conversation",
      "category": "SAPAAN",
      "prompt": "Halo, Fozan!",
      "response": "Halo! Aku Fozan...",
      "messages": [
        {"role": "user", "content": "Halo, Fozan!"},
        {"role": "assistant", "content": "Halo! Aku Fozan..."}
      ],
      "text": "<USER> Halo, Fozan!<END><ASST> Halo! Aku Fozan...<END>"
    }

Pemakaian:
    python scripts/build_hf_dataset.py
    hf upload MrFozan/fozan-mini-dataset hf_dataset --repo-type dataset
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "datasets"
DEFAULT_OUT = ROOT / "hf_dataset"

BLOCK_SEP = "=" * 60
HEADER_RE = re.compile(r"^(CONVERSATION|KAMUS)\s+(\d+)\s*-\s*(.+?)\s*$", re.M)
PAIR_RE = re.compile(r"^USER:\s*(.+?)\s*ASSISTANT:\s*(.+?)\s*$", re.S | re.M)

VAL_FRACTION = 0.12
SPLIT_SEED = 1337

DATASET_CARD = """---
language:
  - id
license: mit
pretty_name: Fozan Mini Indonesian Conversation Dataset
task_categories:
  - text-generation
tags:
  - conversational
  - indonesian
  - instruction-tuning
  - character-level
  - tiny-llm
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/validation.jsonl
---

# Fozan Mini — Indonesian Conversation Dataset

Dataset percakapan bahasa Indonesia yang dipakai untuk melatih
**[Fozan Mini](https://huggingface.co/MrFozan/fozan-mini)**, mini-LLM
735.232 parameter yang dilatih dari nol di CPU.

Dataset ini kecil dan sengaja dibuat sederhana: **225 contoh** percakapan
pendek, bukan korpus besar. Tujuannya adalah mengajari model kecil format
instruksi, gaya jawaban santai-sopan, dan batasan diri — bukan menjadi
sumber pengetahuan umum.

## Isi dataset

| Split | Contoh | Keterangan |
|---|---:|---|
| train | 198 | split training (seed 1337) |
| validation | 27 | split validasi (12%) |
| **total** | **225** | 186 percakapan + 39 entri kamus |

### 186 percakapan — 13 kategori

sapaan · identitas · kemampuan · batasan · keamanan/etika · empati ·
klarifikasi · terjemahan · ringkasan · penjelasan · menulis · sopan santun ·
obrolan

### 39 entri kamus mini

Lima pola tanya (`Apa itu X?`, `Apa arti kata X?`, `X itu apa sih?`,
`Apa maksud kata X?`, `Kata X artinya apa ya?`) dengan jawaban definisi
satu kalimat. Kata langka sengaja dijawab "tidak tahu" agar model tidak
mengarang.

## Struktur data

Setiap baris JSONL memiliki field:

| Field | Tipe | Keterangan |
|---|---|---|
| `id` | string | ID unik, mis. `conversation-001` |
| `source` | string | `conversation` atau `kamus` |
| `category` | string | kategori percakapan / kamus |
| `prompt` | string | pertanyaan pengguna |
| `response` | string | jawaban asisten |
| `messages` | list | format chat `[{"role": "user"}, {"role": "assistant"}]` |
| `text` | string | teks dengan token `<USER>`, `<ASST>`, `<END>` |

## Cara pakai

```python
from datasets import load_dataset

ds = load_dataset("MrFozan/fozan-mini-dataset")
print(ds)
print(ds["train"][0]["messages"])
```

Atau unduh file mentah:

```bash
hf download MrFozan/fozan-mini-dataset data/train.jsonl --repo-type dataset
```

## Keterkaitan dengan model

Dataset ini dipakai pada pipeline:

1. **Pretraining** pada teks chat yang sudah diformat.
2. **Instruction fine-tuning (SFT)** dengan loss masking — loss hanya
   dihitung pada token jawaban.

Model, kode training, evaluasi, dan analisis kegagalan tersedia di
**[GitHub - llm-fozan](https://github.com/mahakammoonlightstudio-beep/llm-fozan)**.

Demo interaktif (model berjalan di browser):
**[Fozan Mini Space](https://huggingface.co/spaces/MrFozan/fozan-mini-demo)**.

## Batasan

* Hanya 225 contoh; tidak cocok untuk melatih model besar atau mengukur
  kemampuan umum.
* Jawaban pendek (rata-rata 60 karakter) dan bergaya percakapan santai.
* Sebagian data disusun secara manual/kurasi, bukan hasil scraping skala
  besar.
* Tidak memuat data pribadi, berita terbaru, atau pengetahuan faktual
  yang diverifikasi.
* Dataset matematika (56 contoh) sengaja tidak dimasukkan; tersedia di
  `data/disabled/` pada repositori GitHub.

## Lisensi

MIT. Bebas dipakai, diubah, dan didistribusikan dengan tetap mencantumkan
hak cipta.

## 🤝 Dukung

- 🇮🇩 Saweria — https://saweria.co/MahakamMoonStudio
- 🌍 PayPal — https://www.paypal.com/paypalme/mrfozan
- 🎁 Sociabuzz — https://sociabuzz.com/mahakam_moonlight_studio/tribe

## Sitasi

```bibtex
@misc{fozanmini2026,
  title  = {Fozan Mini: 735K-parameter Indonesian char-level LLM trained from scratch on CPU},
  author = {Mahakam Moonlight Studio},
  year   = {2026},
  url    = {https://github.com/mahakammoonlightstudio-beep/llm-fozan}
}
```
"""


def parse_file(path: Path):
    """Ambil record dari satu file dataset, termasuk header kategori."""
    text = path.read_text(encoding="utf-8")
    records = []
    for block in text.split(BLOCK_SEP):
        block = block.strip()
        if not block:
            continue
        header = HEADER_RE.search(block)
        if not header:
            continue
        source = header.group(1).lower()
        number = int(header.group(2))
        category = header.group(3).strip()
        body = block[header.end():].strip()
        for match in PAIR_RE.finditer(body):
            prompt = match.group(1).strip()
            response = match.group(2).strip()
            if not prompt or not response:
                continue
            records.append({
                "id": f"{source}-{number:03d}",
                "source": source,
                "category": category,
                "prompt": prompt,
                "response": response,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
                "text": f"<USER> {prompt}<END><ASST> {response}<END>",
            })
    return records


def split_indices(n: int):
    order = list(range(n))
    random.Random(SPLIT_SEED).shuffle(order)
    n_val = max(1, int(round(n * VAL_FRACTION)))
    n_val = min(n_val, n - 1)
    return set(order[:n_val])


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ekspor dataset ke format Hugging Face")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--keep", action="store_true",
                    help="jangan hapus folder tujuan yang sudah ada")
    args = ap.parse_args()

    out = args.out.resolve()
    if out.exists() and not args.keep:
        print(f"Menghapus folder lama: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for name in ("conversation.txt", "kamus.txt"):
        path = DATASET_DIR / name
        if not path.exists():
            raise SystemExit(f"file dataset tidak ditemukan: {path}")
        parsed = parse_file(path)
        print(f"  {name}: {len(parsed)} contoh")
        records.extend(parsed)

    if len(records) != 225:
        print(f"  ! peringatan: jumlah contoh {len(records)}, bukan 225")

    val_idx = split_indices(len(records))
    train = [r for i, r in enumerate(records) if i not in val_idx]
    validation = [r for i, r in enumerate(records) if i in val_idx]

    write_jsonl(out / "data" / "all.jsonl", records)
    write_jsonl(out / "data" / "train.jsonl", train)
    write_jsonl(out / "data" / "validation.jsonl", validation)

    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ("conversation.txt", "kamus.txt"):
        shutil.copy2(DATASET_DIR / name, raw_dir / name)

    (out / "README.md").write_text(DATASET_CARD, encoding="utf-8")

    categories = {}
    for r in records:
        categories[r["category"]] = categories.get(r["category"], 0) + 1
    print(f"\nTotal     : {len(records)}")
    print(f"Train     : {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Kategori  : {len(categories)}")
    print(f"Output    : {out}")
    print("\nUpload:")
    print("  hf upload MrFozan/fozan-mini-dataset hf_dataset --repo-type dataset")


if __name__ == "__main__":
    main()
