"""
fozan/config.py — satu sumber kebenaran untuk path, vocab, dan konfigurasi model.

Semua script mengambil path dari sini, jadi tidak ada lagi file yang
"menebak" lokasi dataset / checkpoint sendiri-sendiri.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

# ---- path proyek (relatif terhadap file ini, bukan cwd) ----
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "datasets"          # dibaca prepare.py & tokenizer
DISABLED_DIR = DATA_DIR / "disabled"        # disisihkan, TIDAK dibaca
PREPARED_DIR = DATA_DIR / "prepared"
CKPT_DIR = ROOT / "checkpoints"

CORPUS_FILE = PREPARED_DIR / "corpus.txt"
VOCAB_FILE = PREPARED_DIR / "vocab.json"
PRETRAIN_CKPT = CKPT_DIR / "fozan_pretrain.pt"
MODEL_CKPT = CKPT_DIR / "fozan_mini.pt"

# ---- token spesial: selalu id 0..3, bukan rangkaian karakter ----
PAD, USER, ASST, END = "<PAD>", "<USER>", "<ASST>", "<END>"
SPECIAL_TOKENS = (PAD, USER, ASST, END)

# ---- protokol data: dipakai bersama oleh finetune.py & evaluate.py ----
VAL_FRACTION = 0.12
SPLIT_SEED = 1337

# ---- arsitektur ----
ARCH = "fozan-gpt-v2"

# Konteks minimum yang dibutuhkan data: contoh terpanjang 298 token setelah
# token spesial, jadi 384 memberi ruang untuk pertanyaan chat yang lebih panjang.
MODEL_CONTEXT = 384


@dataclass
class ModelConfig:
    """Konfigurasi arsitektur. Disimpan di checkpoint, dibaca ulang saat load.

    block_size = 384 dipilih dari data, bukan angka bulat sembarang:
    contoh terpanjang di dataset 317 karakter, jadi konteks 192 (versi lama)
    membuang 25 dari 86 contoh. Dengan token spesial + 384, semuanya masuk.
    """

    vocab_size: int
    dim: int = 128
    layers: int = 4
    heads: int = 4
    kv_heads: int = 2          # GQA: 2 KV head untuk 4 query head
    block_size: int = MODEL_CONTEXT
    dropout: float = 0.05
    rope_base: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def hidden_dim(self) -> int:
        """SwiGLU: 8/3 x dim (bukan 4x) supaya total param MLP sama, kualitas lebih baik."""
        return max(8, int(round(8 * self.dim / 3 / 8)) * 8)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(head_dim=self.head_dim, hidden_dim=self.hidden_dim)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in allowed})
