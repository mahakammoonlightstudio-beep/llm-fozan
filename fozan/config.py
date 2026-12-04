"""
fozan/config.py (v4) — satu sumber kebenaran untuk path, token spesial,
dan arsitektur model.

Profil produksi "Fozan-mini-meme v1.0": transformer decoder ~1 juta
parameter (7 layer, dim 104, vocab BPE 1536) yang dilatih HANYA dari
korpus meme Indonesia. Tokenizer tetap BPE subword karena kata umum
Indonesia harus menjadi satu token; model sekecil ini tidak punya cukup
kapasitas untuk mengeja kata dari huruf.

Arsitektur transformer tetap yang terbukti sejak v2: RoPE + GQA + SwiGLU
+ RMSNorm + QK-norm, tanpa bias, weight tying.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

# ---- identitas rilis ----
MODEL_NAME = "Fozan-mini-meme"
MODEL_VERSION = "1.0"
MODEL_ID = f"{MODEL_NAME} v{MODEL_VERSION}"

# ---- path proyek (relatif terhadap file ini, bukan cwd) ----
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "datasets"          # dibaca prepare.py & tokenizer
EXTRA_DIR = DATA_DIR / "extra"              # teks tambahan untuk korpus BPE/pretrain
DISABLED_DIR = DATA_DIR / "disabled"        # disisihkan, TIDAK dibaca
RAW_DIR = DATA_DIR / "raw"                  # unduhan mentah (tidak masuk git)
PREPARED_DIR = DATA_DIR / "prepared"
CKPT_DIR = ROOT / "checkpoints"

CORPUS_FILE = PREPARED_DIR / "corpus.txt"
VOCAB_FILE = PREPARED_DIR / "vocab.json"
MEME_EVAL_FILE = PREPARED_DIR / "meme_eval.jsonl"
MEME_SPLIT_FILE = PREPARED_DIR / "meme_split.json"
MEME_DATASET_FILE = DATASET_DIR / "meme_id.txt"
MEME_EXTRA_FILE = EXTRA_DIR / "meme_corpus.txt"
PRETRAIN_CKPT = CKPT_DIR / "fozan_meme_pretrain.pt"
MODEL_CKPT = CKPT_DIR / "fozan_mini_meme.pt"

# ---- token spesial: selalu id 0..4, bukan rangkaian karakter ----
# <UNK> baru di v3: karakter di luar vocab dipetakan ke sini (dilaporkan),
# bukan dibuang diam-diam seperti v2.
PAD, USER, ASST, END, UNK = "<PAD>", "<USER>", "<ASST>", "<END>", "<UNK>"
SPECIAL_TOKENS = (PAD, USER, ASST, END, UNK)

# ---- protokol data: dipakai bersama oleh finetune.py & evaluate.py ----
VAL_FRACTION = 0.12
SPLIT_SEED = 1337

# ---- arsitektur ----
ARCH = "fozan-gpt-v3-bpe"

# Konteks 256 token subword. Contoh SFT meme terpanjang dijaga < 240 token
# oleh scripts/build_meme_dataset.py, jadi 256 memberi ruang aman.
MODEL_CONTEXT = 256

# Target vocab default BPE (dapat di-override: python scripts/prepare.py --vocab N)
DEFAULT_VOCAB_SIZE = 1536


@dataclass
class ModelConfig:
    """Konfigurasi arsitektur. Disimpan di checkpoint, dibaca ulang saat load.

    Profil 1 juta parameter:
      vocab 1536 x dim 104 (embedding, weight-tied)   = 159.744
      7 blok x (GQA 104->208 + proj 104 + SwiGLU 280) = 837.200
      RMSNorm + QK-norm                               = ~3.200
      total                                           = 1.000.142
    """

    vocab_size: int
    dim: int = 104
    layers: int = 7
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
