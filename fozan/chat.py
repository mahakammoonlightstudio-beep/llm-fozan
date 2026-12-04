"""
fozan/chat.py (v3) — engine inference Fozan (dipakai chat.py, evaluate.py,
probes.py, dan probes training).

Satu implementasi prompt + satu implementasi pemangkasan jawaban, supaya
tidak ada tiga salinan logika yang berbeda.

Setelan sampling disesuaikan untuk model subword:

  * temperature 0.3 — model sekecil ini cepat keluar jalur kalau disampling
    liar; distribusi subword lebih tajam dari char-level, jadi 0.3 aman dan
    jawaban tetap bervariasi,
  * top-k 20 / top-p 0.85 — ekor distribusi isinya kata yang nyambung salah,
  * repetition penalty 1.25 — mencegah loop kata (mis. "oke oke oke"),
  * berhenti di <END> atau newline — jawaban dataset selalu satu baris,
  * maks 120 token — jawaban dataset ~10-40 token subword; 120 memberi ruang.

Karena tokenizer BPE, karakter di luar vocab TIDAK dibuang diam-diam:
mereka jadi <UNK> (satu token) dan dilaporkan lewat unknown_chars().
"""
from __future__ import annotations

import re

import torch

from .config import MODEL_CKPT, USER
from .model import FozanGPT
from .tokenizer import Tokenizer
from .trainer import load_checkpoint


def finish_answer(text: str) -> str:
    """Rapikan jawaban mentah: buang sisa baris baru, rapikan spasi."""
    text = text.split("\n", 1)[0]
    return re.sub(r"\s+", " ", text).strip()


def generate_answer(model, tok: Tokenizer, question, *, temperature=0.3,
                    top_k=20, top_p=0.85, max_new_tokens=120,
                    repetition_penalty=1.25) -> str:
    """Susun prompt -> generate -> potong di stop token -> rapikan.

    Untuk jawaban greedy (probe & uji konsistensi): temperature=0.01,
    top_k=1, top_p=1.0 — hasilnya deterministik.
    """
    prompt = tok.encode_prompt(question)
    ctx = model.cfg.block_size
    device = next(model.parameters()).device
    idx = torch.tensor([prompt[-ctx:]], dtype=torch.long, device=device)
    stop = [tok.end_id, tok.asst_id, tok.pad_id, tok.user_id, tok.unk_id]
    newline = tok.stoi.get("\n")
    if newline is not None:
        stop.append(newline)

    was_training = model.training
    model.eval()
    try:
        out = model.generate(
            idx, max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
            stop_tokens=tuple(stop))
    finally:
        if was_training:
            model.train()
    generated = out[0].tolist()[len(prompt[-ctx:]):]
    return finish_answer(tok.decode(generated))


class ChatEngine:
    def __init__(self, ckpt_path=MODEL_CKPT, use_int8: bool = False,
                 device="cpu"):
        model, tokenizer, meta = load_checkpoint(ckpt_path, device=device)
        if use_int8:
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8)
        self.model: FozanGPT = model
        self.tok: Tokenizer = tokenizer
        self.meta = meta

    # ---------------- info ----------------
    @property
    def params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def describe(self) -> str:
        bits = [f"{self.params:,} params",
                f"vocab {self.tok.vocab_size} (BPE)",
                f"konteks {self.model.cfg.block_size}"]
        val = self.meta.get("selected_val",
                            self.meta.get("final_val", self.meta.get("val")))
        epoch = self.meta.get("selected_epoch",
                             self.meta.get("final_epoch", self.meta.get("epoch")))
        if val is not None:
            kind = self.meta.get("selected", "final")
            if self.meta.get("epoch") is not None:
                bits.append(f"val {val:.3f} (epoch {epoch})")
            else:
                bits.append(f"val {val:.3f} (epoch {epoch}, {kind})")
        elif self.meta.get("best_val") is not None:
            bits.append(f"val {self.meta['best_val']:.3f} "
                        f"(epoch {self.meta.get('best_epoch')})")
        return " | ".join(bits)

    # ---------------- inference ----------------
    def answer(self, question, temperature=0.3, top_k=20, top_p=0.85,
               max_new_tokens=120, repetition_penalty=1.25) -> str:
        dropped = self.tok.unknown_chars(question)
        if dropped:
            print(f"  (peringatan: karakter di luar vocab jadi <UNK>: {dropped})")
        return generate_answer(
            self.model, self.tok, question, temperature=temperature,
            top_k=top_k, top_p=top_p, max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty)
