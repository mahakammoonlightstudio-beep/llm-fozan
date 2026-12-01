"""
fozan/chat.py — engine inference Fozan (dipakai chat.py, evaluate.py, app.py,
dan probes.py).

Satu implementasi prompt + satu implementasi pemangkasan jawaban, supaya
tidak ada lagi tiga salinan logika yang berbeda.

Setelan sampling disesuaikan dengan model 735 ribu parameter char-level:

  * temperature 0.3 — model sekecil ini cepat keluar jalur kalau disampling
    liar; 0.7 (default lama) menghasilkan kata yang mirip tapi salah,
  * top-k 20 / top-p 0.85 — ekor distribusi char-level isinya typo,
  * repetition penalty 1.25 — char-level mudah mengulang suku kata,
  * berhenti di newline — jawaban dataset selalu satu baris, jadi newline
    berarti model mulai mengarang blok percakapan baru,
  * maks 160 token — jawaban terpanjang di dataset 134 karakter.

`generate_answer()` dipakai bersama oleh ChatEngine, probe training, dan
evaluasi, jadi ketiganya benar-benar mengukur hal yang sama.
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


def generate_answer(model, tok, question, *, temperature=0.3, top_k=20,
                    top_p=0.85, max_new_tokens=160,
                    repetition_penalty=1.25) -> str:
    """Susun prompt -> generate -> potong di stop token -> rapikan.

    Untuk jawaban greedy (probe & uji konsistensi): temperature=0.01,
    top_k=1, top_p=1.0 — hasilnya deterministik.
    """
    prompt = tok.encode_prompt(question)
    ctx = model.cfg.block_size
    idx = torch.tensor([prompt[-ctx:]], dtype=torch.long)
    stop = [tok.end_id, tok.asst_id, tok.pad_id, tok.special_ids[USER]]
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
    def __init__(self, ckpt_path=MODEL_CKPT, use_int8: bool = False):
        model, tokenizer, meta = load_checkpoint(ckpt_path)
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
                f"konteks {self.model.cfg.block_size}"]
        val = self.meta.get("selected_val", self.meta.get("final_val"))
        epoch = self.meta.get("selected_epoch", self.meta.get("final_epoch"))
        if val is not None:
            kind = self.meta.get("selected", "final")
            bits.append(f"val {val:.3f} (epoch {epoch}, {kind})")
        elif self.meta.get("best_val") is not None:
            bits.append(f"val {self.meta['best_val']:.3f} "
                        f"(epoch {self.meta.get('best_epoch')})")
        return " | ".join(bits)

    # ---------------- inference ----------------
    def answer(self, question, temperature=0.3, top_k=20, top_p=0.85,
               max_new_tokens=160, repetition_penalty=1.25) -> str:
        dropped = self.tok.unknown_chars(question)
        if dropped:
            print(f"  (peringatan: karakter di luar vocab dibuang: {dropped})")
        return generate_answer(
            self.model, self.tok, question, temperature=temperature,
            top_k=top_k, top_p=top_p, max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty)
