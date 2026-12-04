"""
fozan/data.py — parsing dataset, split train/val, dan pembentukan batch.

Prinsip: satu definisi split dipakai oleh build dataset, finetune, dan eval,
sehingga angka val loss di log benar-benar berasal dari data yang tidak
dilihat model. `load_group_split()` membaca manifest yang ditulis
scripts/build_meme_dataset.py; jangan menghitung ulang split dari subset SFT.

`extra_documents()` membaca data/extra/*.txt — teks tambahan di luar pasangan
USER/ASSISTANT yang hanya dipakai untuk korpus BPE & pretraining, tidak pernah
masuk SFT.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch

from .config import (DATASET_DIR, EXTRA_DIR, ModelConfig, SPLIT_SEED,
                     VAL_FRACTION)
from .tokenizer import Tokenizer

BLOCK_SEP = "=" * 60

# Penanda grup opsional: semua pasangan dari meme yang sama memakai GROUP
# yang sama, sehingga split train/val bisa dilakukan per-meme (bukan per
# pasangan) dan validasi tidak pernah melihat meme yang sama sekali.
GROUP_RE = re.compile(r"^GROUP:[ \t]*(\S+)[ \t]*$", re.M)

# Segmen blok: dari "USER:" sampai "ASSISTANT:" lalu sampai akhir segmen
# (atau USER: berikutnya). Jawaban boleh multi-baris di sumber dan dirapikan
# jadi satu baris. Regex lama v2 memakai '$' (re.M) sehingga jawaban
# multi-baris TERPOTONG di akhir baris pertamanya — bug yang baru ketahuan
# di v3 lewat tools/check_dataset.py.
PAIR_RE = re.compile(r"^USER:[ \t]*(.+?)[ \t]*\nASSISTANT:[ \t]*(.+)\Z", re.S)


def _take_group(block: str):
    """Ambil GROUP pertama dari satu blok dan buang barisnya."""
    m = GROUP_RE.search(block)
    group = m.group(1) if m else None
    if m:
        block = GROUP_RE.sub("", block, count=1)
    return group, block


def _pairs_from_block(block: str):
    """Ambil pasangan USER/ASSISTANT dari satu blok (boleh lebih dari satu).

    Jawaban multi-baris digabung: spasi berlebih dipangkas, newline jadi
    spasi — supaya format jawaban tetap SATU BARIS (chat berhenti di
    newline, jadi jawaban latihan tidak boleh mengandung newline di tengah).
    """
    block = GROUP_RE.sub("", block).strip()
    if not block:
        return
    for seg in re.split(r"(?=^USER:)", block, flags=re.M):
        seg = seg.strip()
        if not seg:
            continue
        m = PAIR_RE.match(seg)
        if m:
            user = " ".join(m.group(1).split())
            assistant = " ".join(m.group(2).split())
            if user and assistant:
                yield user, assistant


# --------------------------------------------------------------------------- #
# membaca dataset
# --------------------------------------------------------------------------- #
def dataset_files():
    files = sorted(DATASET_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"Tidak ada dataset di {DATASET_DIR}")
    return files


def parse_dataset_records(path: Path):
    """Semua pasangan + GROUP opsional dari satu file.

    Mengembalikan list (group, user, assistant). group bernilai None untuk
    dataset lama yang tidak punya penanda GROUP.
    """
    text = Path(path).read_text(encoding="utf-8")
    records = []
    for block in text.split(BLOCK_SEP):
        group, body = _take_group(block)
        for user, assistant in _pairs_from_block(body):
            records.append((group, user, assistant))
    return records


def parse_dataset(path: Path):
    """Ambil semua pasangan USER/ASSISTANT dari satu file dataset."""
    return [(u, a) for _, u, a in parse_dataset_records(path)]


def load_examples(paths=None):
    paths = paths or dataset_files()
    pairs = []
    for p in paths:
        pairs.extend(parse_dataset(p))
    if not pairs:
        raise SystemExit("Tidak ada pasangan USER/ASSISTANT ditemukan.")
    return pairs


def load_examples_grouped(paths=None):
    """Seperti load_examples, tapi ikut mengembalikan id grup per pasangan.

    Dataset tanpa penanda GROUP tetap bisa dipakai: semua grup bernilai None
    dan pemanggil otomatis memakai split per-pasangan yang lama.
    """
    paths = paths or dataset_files()
    pairs, groups = [], []
    for p in paths:
        for group, user, assistant in parse_dataset_records(p):
            pairs.append((user, assistant))
            groups.append(group)
    if not pairs:
        raise SystemExit("Tidak ada pasangan USER/ASSISTANT ditemukan.")
    return pairs, groups


def raw_documents(paths=None):
    """Dokumen teks mentah untuk pretraining: header & GROUP dibuang, per blok."""
    paths = paths or dataset_files()
    docs = []
    for p in paths:
        text = Path(p).read_text(encoding="utf-8").split(BLOCK_SEP, 1)[-1]
        for block in text.split(BLOCK_SEP):
            block = GROUP_RE.sub("", block).strip()
            if block:
                docs.append(block)
    return docs


def extra_documents():
    """Teks tambahan dari data/extra/*.txt (satu file = satu dokumen).

    Tidak dipakai SFT; hanya memperkaya statistik BPE dan korpus pretraining.
    """
    if not EXTRA_DIR.exists():
        return []
    docs = []
    for p in sorted(EXTRA_DIR.glob("*.txt")):
        text = p.read_text(encoding="utf-8").strip()
        if text:
            docs.append(text)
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


def split_group_ids(groups, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Bagi id grup unik menjadi (train_groups, val_groups).

    Grup berawalan "core-" selalu masuk train (contoh obrolan inti yang
    harus dipelajari model). Grup lain diacak deterministik.
    """
    unique = sorted({g for g in groups if g})
    forced = {g for g in unique if g.startswith("core-")}
    candidates = [g for g in unique if g not in forced]
    order = list(candidates)
    random.Random(seed).shuffle(order)
    n_val = int(round(len(unique) * val_fraction)) if candidates else 0
    n_val = max(0, min(n_val, len(candidates) - 1))
    val_groups = set(order[:n_val])
    return set(unique) - val_groups, val_groups


def load_group_split(path):
    """Baca manifest split per-grup (ditulis scripts/build_meme_dataset.py).

    Manifest adalah SATU sumber kebenaran: data SFT hanya memuat grup yang
    punya pasangan, sedangkan build menyimpan split dari seluruh baris. Tanpa
    manifest, split finetune bisa bergeser dan tugas evaluasi held-out bocor
    ke training.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    train = {str(g) for g in data.get("train", [])}
    val = {str(g) for g in data.get("val", [])}
    if not train or not val:
        raise ValueError(f"manifest split tidak lengkap: {path}")
    overlap = train & val
    if overlap:
        raise ValueError(f"manifest split tumpang tindih: {sorted(overlap)[:5]}")
    return train, val


def split_grouped_examples(pairs, groups, val_fraction=VAL_FRACTION,
                           seed=SPLIT_SEED):
    """Split per grup: semua pasangan dari meme yang sama masuk sisi yang sama.

    Dataset tanpa GROUP memakai split per-pasangan lama agar kompatibel.
    Ini mencegah kebocoran yang paling berbahaya di dataset sintetis:
    beberapa pertanyaan dari meme yang sama muncul di train dan val sekaligus.
    """
    if len(pairs) != len(groups):
        raise ValueError("jumlah pairs dan groups harus sama")
    if not any(groups):
        return split_examples(pairs, val_fraction, seed)

    resolved = [g if g else f"__row_{i}" for i, g in enumerate(groups)]
    train_groups, val_groups = split_group_ids(resolved, val_fraction, seed)
    train = [p for p, g in zip(pairs, resolved) if g in train_groups]
    val = [p for p, g in zip(pairs, resolved) if g in val_groups]
    if not val:
        raise SystemExit(
            "Split grup menghasilkan validasi kosong. Tambah data atau "
            "turunkan --val-fraction.")
    return train, val


def split_documents(docs, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    """Split per dokumen, bukan per posisi karakter.

    Split per posisi membuat data validasi selalu ekor korpus = topik yang
    berbeda total, jadi val loss mengukur "beda topik", bukan generalisasi.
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

    Pretraining melihat urutan token identik dengan fine-tuning, jadi
    checkpoint awalnya sudah tahu format & gaya jawaban.
    """
    ids = []
    for user, assistant in pairs:
        x, _, _ = tokenizer.encode_example(user, assistant)
        ids.extend(x)
        ids.append(tokenizer.end_id)
    return torch.tensor(ids, dtype=torch.long)


def docs_stream(docs, tokenizer: Tokenizer) -> torch.Tensor:
    """Dokumen teks mentah (data/extra) -> stream token, dipisah newline ganda."""
    return encode_text(tokenizer, "\n\n".join(docs))


def batch_windows(data: torch.Tensor, batch_size, block_size, device="cpu"):
    """Batch teks kontinu (pretraining): window acak, target geser 1.

    Mengembalikan (x, y, mask) seperti batch fine-tuning. Di pretraining semua
    token adalah target, jadi mask=None (loss dihitung di semua posisi).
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

    Contoh yang tidak muat konteks dilaporkan dan training berhenti dengan
    pesan jelas — tidak ada lagi contoh terbuang diam-diam.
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
    """Ambil satu window berurutan dari daftar yang sudah diurutkan per panjang."""
    n = len(items)
    batch_size = min(batch_size, n)
    start = rng.randint(0, n - batch_size)
    return pad_batch(items[start:start + batch_size], pad_id)


def fixed_windows(data: torch.Tensor, block_size, n=8, device="cpu"):
    """n window validasi TETAP, tersebar merata di korpus."""
    if len(data) <= block_size + 1:
        raise SystemExit(
            f"korpus validasi {len(data)} token < block_size {block_size}+1")
    span = block_size + 1
    max_start = len(data) - span
    stride = max(1, max_start // max(n, 1))
    batches = []
    for i in range(n):
        start = min(i * stride, max_start)
        chunk = data[start:start + span]
        batches.append((chunk[:-1].unsqueeze(0).to(device),
                        chunk[1:].unsqueeze(0).to(device), None))
    return batches


def epoch_batches(items, batch_size, rng, pad_id):
    """Satu epoch penuh: SETIAP contoh masuk tepat satu kali.

    Urutan diacak, diurutkan per panjang di dalam potongan 32 (padding
    minimal), lalu dibatch penuh dan urutan batch-nya diacak lagi.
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
    """Batch validasi tetap (deterministik)."""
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
    chars = [len(u) + len(a) for u, a in pairs]
    return {
        "contoh": len(pairs),
        "token_terpendek": min(lens),
        "token_rata2": round(sum(lens) / len(lens)),
        "token_terpanjang": max(lens),
        "char_rata2": round(sum(chars) / len(chars)),
        "kompresi": round(sum(chars) / max(1, sum(lens)), 2),
        "konteks_model": cfg.block_size,
        "muat_semua": max(lens) <= cfg.block_size,
    }
