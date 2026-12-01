"""
fozan/tokenizer.py — tokenizer char-level dengan token spesial sungguhan.

Perbedaan penting dari versi lama: `<USER>`, `<ASST>`, `<END>`, `<PAD>`
adalah SATU token (id 0..3), bukan rangkaian karakter `< U S E R >`.
Efeknya:
  - tidak ada lagi karakter yang hilang diam-diam (dulu `<` dan `>` tidak
    ada di vocab pretraining sehingga marker ter-encode jadi "USER"/"END"),
  - prompt jadi lebih pendek 19 karakter per contoh -> konteks lebih lega,
  - batas pertanyaan/jawaban jadi eksplisit untuk model dan untuk generator.
"""
from __future__ import annotations

import json

from .config import ASST, END, PAD, SPECIAL_TOKENS, USER


class Tokenizer:
    def __init__(self, itos, stoi):
        self.itos = list(itos)
        self.stoi = dict(stoi)
        missing = [s for s in SPECIAL_TOKENS if s not in self.stoi]
        if missing:
            raise ValueError(f"vocab.json tidak punya token spesial: {missing}")
        self.special_ids = {s: self.stoi[s] for s in SPECIAL_TOKENS}
        self._specials = sorted(self.special_ids, key=len, reverse=True)
        self._space = self.encode(" ") or []

    # ---------------- bangun & simpan ----------------
    @classmethod
    def build(cls, texts, extra_chars=""):
        """Bangun vocab: 4 token spesial (id 0..3) + semua karakter unik."""
        chars = set(extra_chars) | {"\n"}
        for t in texts:
            chars.update(t)
        body = sorted(chars)
        itos = list(SPECIAL_TOKENS) + body
        return cls(itos, {s: i for i, s in enumerate(itos)})

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return cls(v["itos"], v["stoi"])

    def save(self, path, meta=None):
        payload = {"itos": self.itos, "stoi": self.stoi,
                   "special": self.special_ids}
        if meta:
            payload["meta"] = meta
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    # ---------------- inti ----------------
    def encode(self, text, strict=False):
        """Teks -> id token. Token spesial dikenali lebih dulu.

        strict=True  -> ValueError kalau ada karakter di luar vocab
                        (dipakai saat menyiapkan data: kegagalan harus terlihat).
        strict=False -> karakter asing (mis. emoji yang diketik user) dibuang,
                        dan itu dilaporkan lewat unknown_chars().
        """
        ids, unknown, i = [], [], 0
        while i < len(text):
            for s in self._specials:
                if text.startswith(s, i):
                    ids.append(self.special_ids[s])
                    i += len(s)
                    break
            else:
                c = text[i]
                if c in self.stoi:
                    ids.append(self.stoi[c])
                else:
                    unknown.append(c)
                i += 1
        if unknown and strict:
            raise ValueError(f"karakter di luar vocab: {sorted(set(unknown))}")
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def unknown_chars(self, text):
        """Karakter teks yang tidak bisa di-encode (untuk peringatan di chat)."""
        stripped = text
        for s in self._specials:
            stripped = stripped.replace(s, "")
        return sorted({c for c in stripped if c not in self.stoi})

    # ---------------- format instruksi ----------------
    def encode_prompt(self, user_text):
        """`[USER] pertanyaan [END] [ASST] ` — persis format yang dipakai training."""
        return ([self.special_ids[USER]] + self.encode(" " + user_text.strip())
                + [self.special_ids[END], self.special_ids[ASST]] + self._space)

    def encode_example(self, user_text, assistant_text, max_len=None):
        """`[USER] q [END] [ASST] a [END]` -> (x, y, mask) siap training.

        Perhatikan: `encode_prompt` sudah berakhir dengan SATU spasi setelah
        `<ASST>`. Dulu di sini ditambah satu spasi lagi, sehingga training
        melihat `<ASST>  jawaban` (dua spasi) sementara generate hanya melihat
        `<ASST> jawaban` (satu spasi). Model jadi menghabiskan token pertama
        untuk memprediksi spasi ekstra dan distribusi awalnya bergeser.

        mask bernilai 1 hanya di posisi token jawaban (termasuk karakter
        pertama jawaban), 0 di pertanyaan dan padding.
        """
        q = self.encode_prompt(user_text)
        a = self.encode(assistant_text.strip()) + [self.special_ids[END]]
        full = q + a
        if max_len is not None and len(full) > max_len:
            full = full[:max_len]
        x, y = full[:-1], full[1:]
        # y[i] berasal dari full[i+1]; posisi jawaban mulai di index len(q)-1
        mask = [0] * (len(q) - 1) + [1] * len(a)
        return x, y, mask[: len(x)]

    # ---------------- info ----------------
    @property
    def pad_id(self):
        return self.special_ids[PAD]

    @property
    def end_id(self):
        return self.special_ids[END]

    @property
    def asst_id(self):
        return self.special_ids[ASST]

    @property
    def vocab_size(self):
        return len(self.itos)

    def __len__(self):
        return len(self.itos)

    def __repr__(self):
        return f"Tokenizer(vocab={self.vocab_size}, specials={list(self.special_ids)})"
