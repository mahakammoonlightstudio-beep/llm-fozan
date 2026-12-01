"""
fozan/data.py — parsing dataset, split train/val, dan pembentukan batch.

Prinsip: satu definisi split dipakai oleh finetune.py DAN evaluate.py,
sehingga angka val loss di log benar-benar berasal dari data yang tidak
dilihat model (versi lama memakai dua split berbeda: rng(42) di finetune,
"10% terakhir" di evaluate).
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import torch

from .config import DATASET_DIR, ModelConfig, SPLIT_SEED, VAL_FRACTION
from .tokenizer import Tokenizer

BLOCK_SEP = "=" * 60

# USER: ... (newline) ASSISTANT: ...
PAIR_RE = re.compile(r"^USER:\s*(.+?)\s*ASSISTANT:\s*(.+?)\s*$", re.S | re.M)


# --------------------------------------------------------------------------- #
# membaca dataset
# --------------------------------------------------------------------------- #
def dataset_files():
    files = sorted(DATASET_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"Tidak ada dataset di {DATASET_DIR}")
    return files


def parse_dataset(path: Path):
    """Ambil semua pasangan USER/ASSISTANT dari satu file dataset."""
    text = Path(path).read_text(encoding="utf-8")
    pairs = []
    for block in text.split(BLOCK_SEP):
        for m in PAIR_RE.finditer(block.strip()):
            user, assistant = m.group(1).strip(), m.group(2).strip()
            if user and assistant:
                pairs.append((user, assistant))
    return pairs


def load_examples(paths=None):
    paths = paths or dataset_files()
    pairs = []
    for p in paths:
        pairs.extend(parse_dataset(p))
    if not pairs:
        raise SystemExit("Tidak ada pasangan USER/ASSISTANT ditemukan.")
    return pairs


def raw_documents(paths=None):
    """Dokumen teks mentah untuk pretraining: header dibuang, per blok."""
    paths = paths or dataset_files()
    docs = []
    for p in paths:
        text = Path(p).read_text(encoding="utf-8").split(BLOCK_SEP, 1)[-1]
        for block in text.split(BLOCK_SEP):
            block = block.strip()
            if block:
                docs.append(block)
    return docs


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #
def split_examples(pairs, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Split acak deterministik. Satu-satunya split yang boleh dipakai."""
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(pairs) * val_fraction)))
    n_val = min(n_val, len(pairs) - 1)
    val_idx = set(order[:n_val])
    train = [p for i, p in enumerate(pairs) if i not in val_idx]
    val = [p for i, p in enumerate(pairs) if i in val_idx]
    return train, val


def split_documents(docs, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Split per dokumen, bukan per posisi karakter.

    Split per posisi (versi lama) membuat data validasi selalu ekor korpus =
    topik yang berbeda total, jadi val loss mengukur "beda topik", bukan
    "kemampuan menggeneralisasi".
    """
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(docs) * val_fraction)))
    n_val = min(n_val, len(docs) - 1)
    val_idx = set(order[:n_val])
    train = [d for i, d in enumerate(docs) if i not in val_idx]
    val = [d for i, d in enumerate(docs) if i in val_idx]
    return "\n\n".join(train), "\n\n".join(val)


# --------------------------------------------------------------------------- #
# batch
# --------------------------------------------------------------------------- #
def encode_text(tokenizer: Tokenizer, text: str) -> torch.Tensor:
    """Seluruh korpus -> tensor id (sekali encode, dipakai terus)."""
    return torch.tensor(tokenizer.encode(text, strict=True), dtype=torch.long)


def chat_stream(pairs, tokenizer: Tokenizer) -> torch.Tensor:
    """Korpus pretraining dalam FORMAT CHAT yang sama dengan fine-tuning.

    Dulu pretraining membaca teks mentah ("USER: ... ASSISTANT: ..."), lalu
    fine-tuning memakai token <USER>/<ASST>/<END> yang embedding-nya masih
    acak. Sekarang pretraining melihat urutan token yang identik dengan
    fine-tuning, jadi checkpoint awalnya sudah tahu format & gaya jawaban.
    """
    ids = []
    for user, assistant in pairs:
        x, _, _ = tokenizer.encode_example(user, assistant)
        ids.extend(x)
        ids.append(tokenizer.end_id)
    return torch.tensor(ids, dtype=torch.long)


def batch_windows(data: torch.Tensor, batch_size, block_size, device="cpu"):
    """Batch teks kontinu (pretraining): window acak, target geser 1.

    Mengembalikan (x, y, mask) seperti batch fine-tuning. Di pretraining semua
    token adalah target, jadi mask=None (loss dihitung di semua posisi).
    Dulu fungsi ini mengembalikan 2 nilai saja, sehingga `run_training` yang
    membongkar 3 nilai gagal: ValueError: not enough values to unpack.
    """
    if len(data) <= block_size + 1:
        raise SystemExit(
            f"korpus {len(data)} token < block_size {block_size}+1; kecilkan --block")
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device), None


def encode_examples(pairs, tokenizer: Tokenizer, block_size: int):
    """Encode SEMUA contoh sekali di awal (bukan tiap batch).

    Versi lama meng-encode ulang tiap batch (~12.000 kali untuk 1500 step)
    padahal hasilnya selalu sama. Selain itu contoh yang lebih panjang dari
    konteks DIBUANG DIAM-DIAM di versi lama (29% dataset!). Sekarang:
    contoh yang tidak muat dilaporkan, lalu berhenti dengan pesan jelas.
    """
    items, too_long = [], []
    for user, assistant in pairs:
        try:
            x, y, m = tokenizer.encode_example(user, assistant)
        except ValueError as exc:
            raise SystemExit(f"Contoh tidak bisa di-encode: {exc}") from exc
        if len(x) > block_size:
            too_long.append((len(x), user))
            continue
        items.append({"x": x, "y": y, "m": m, "len": len(x)})
    if too_long:
        worst = max(too_long)[0]
        detail = ", ".join(f"{n} tok: {q[:40]}" for n, q in sorted(too_long)[:3])
        raise SystemExit(
            f"{len(too_long)}/{len(pairs)} contoh lebih panjang dari konteks "
            f"{block_size} (terpanjang {worst}). Contoh: {detail}\n"
            f"Naikkan block_size di fozan/config.py atau pendekkan jawabannya.")
    return items


def pad_batch(chunk, pad_id):
    """Dynamic padding ke panjang terpanjang DI BATCH ini (bukan block_size)."""
    T = max(it["len"] for it in chunk)
    xs = [it["x"] + [pad_id] * (T - len(it["x"])) for it in chunk]
    ys = [it["y"] + [pad_id] * (T - len(it["y"])) for it in chunk]
    ms = [it["m"] + [0] * (T - len(it["m"])) for it in chunk]
    return (torch.tensor(xs, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(ms, dtype=torch.float))


def sample_batch(items, batch_size, rng, pad_id):
    """Ambil satu window berurutan dari daftar yang sudah diurutkan per panjang.

    Bucketing: window berurutan berisi contoh sepanjang mirip -> padding
    minimal. Tidak ada encode ulang, tidak ada contoh terbuang, dan tidak ada
    loop tak berujung saat banyak contoh terlalu panjang.
    """
    n = len(items)
    batch_size = min(batch_size, n)
    start = rng.randint(0, n - batch_size)
    return pad_batch(items[start:start + batch_size], pad_id)


def fixed_windows(data: torch.Tensor, block_size, n=8, device="cpu"):
    """n window validasi TETAP, tersebar merata di korpus.

    Dipakai pretraining: val loss deterministik dan murah (batch 1), bukan
    window acak yang berubah tiap evaluasi.
    """
    if len(data) <= block_size + 1:
        raise SystemExit(
            f"korpus validasi {len(data)} token < block_size {block_size}+1")
    span = block_size + 1
    max_start = len(data) - span
    stride = max(1, max_start // max(n, 1))
    batches = []
    for i in range(n):
        # clamp: window terakhir dulu bisa terpotong kalau stride membulat,
        # sehingga batch validasi lebih pendek dari window yang lain.
        start = min(i * stride, max_start)
        chunk = data[start:start + span]
        batches.append((chunk[:-1].unsqueeze(0).to(device),
                        chunk[1:].unsqueeze(0).to(device), None))
    return batches


def epoch_batches(items, batch_size, rng, pad_id):
    """Satu epoch penuh: SETIAP contoh masuk tepat satu kali.

    `sample_batch` lama mengambil window acak dari daftar terurut panjang,
    sehingga sebagian contoh bisa muncul berkali-kali sementara yang lain
    tidak pernah terlihat dalam satu epoch. Di sini urutan diacak, diurutkan
    per panjang di dalam potongan 32 (padding minimal), lalu dibatch penuh
    dan urutan batch-nya diacak lagi.
    """
    n = len(items)
    if n == 0:
        return []
    batch_size = max(1, min(batch_size, n))
    order = list(range(n))
    rng.shuffle(order)
    chunk = max(batch_size * 4, 32)
    order = [i for s in range(0, n, chunk)
             for i in sorted(order[s:s + chunk], key=lambda i: items[i]["len"])]
    batches = [pad_batch([items[i] for i in order[s:s + batch_size]], pad_id)
               for s in range(0, n, batch_size)]
    rng.shuffle(batches)
    return batches


def fixed_batches(items, batch_size, pad_id):
    """Batch validasi tetap (deterministik) — val loss tidak berubah-ubah
    hanya karena batch-nya diacak."""
    batch_size = max(1, min(batch_size, len(items)))
    return [pad_batch(items[i:i + batch_size], pad_id)
            for i in range(0, len(items), batch_size)]


def sort_by_length(items):
    return sorted(items, key=lambda it: it["len"])


# --------------------------------------------------------------------------- #
# laporan
# --------------------------------------------------------------------------- #
def describe(pairs, tokenizer: Tokenizer, cfg: ModelConfig):
    lens = [len(tokenizer.encode_example(u, a)[0]) + 1 for u, a in pairs]
    return {
        "contoh": len(pairs),
        "token_terpendek": min(lens),
        "token_rata2": round(sum(lens) / len(lens)),
        "token_terpanjang": max(lens),
        "konteks_model": cfg.block_size,
        "muat_semua": max(lens) <= cfg.block_size,
    }
