"""
Fozan Mini — paket inti.

Semua bagian pipeline memakai paket ini:
    python scripts/prepare.py    -> fozan.data
    python scripts/pretrain.py   -> fozan.model + fozan.trainer
    python scripts/finetune.py   -> fozan.data + fozan.trainer
    python scripts/evaluate.py   -> fozan.chat
    python scripts/chat.py       -> fozan.chat
"""
from .config import ARCH, ModelConfig
from .model import FozanGPT
from .tokenizer import Tokenizer

__all__ = ["ARCH", "ModelConfig", "FozanGPT", "Tokenizer"]
__version__ = "2.0.0"
