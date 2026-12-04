"""
fozan/tokenizer.py (v3) — tokenizer subword BPE dengan token spesial sungguhan.

API-nya sengaja sama dengan v2 (encode/decode/encode_prompt/encode_example)
supaya seluruh pipeline (data.py, trainer.py, chat.py, evaluate.py) tinggal
dipakai tanpa perubahan logika. Yang berbeda di dalam:

  * encode memakai merges BPE (fozan/bpe.py), bukan satu id per karakter —
    "kamu" biasanya 1 token, bukan 4,
  * <USER>, <ASST>, <END>, <PAD>, <UNK> tetap SATU token (id 0..4),
  * karakter di luar vocab tidak dibuang diam-diam: dipetakan ke <UNK>
    dan dilaporkan lewat unknown_chars() (strict=True tetap melempar
    ValueError saat menyiapkan data — kegagalan harus terlihat).
"""
from __future__ import annotations

import json

from . import bpe
from .config import ASST, END, PAD, SPECIAL_TOKENS, UNK, USER

VOCAB_VERSION = 3


class Tokenizer:
    def __init__(self, itos, stoi, merges, special_ids):
        self.itos = list(itos)
        self.stoi = dict(stoi)
        self.merges = [tuple(m) for m in merges]
        self.ranks = {p: i for i, p in enumerate(self.merges)}
        missing = [s for s in SPECIAL_TOKENS if s not in self.stoi]
        if missing:
            raise ValueError(f"vocab tidak punya token spesial: {missing}")
        self.special_ids = dict(special_ids)
        self._specials = sorted(self.special_ids, key=len, reverse=True)
        self.unk_id = self.stoi[UNK]
        self._cache: dict[str, list[int]] = {}

    # ---------------- bangun & simpan ----------------
    @classmethod
    def build(cls, texts, vocab_size: int = 2048, log_every: int = 0):
        """Latih BPE dari teks: 5 token spesial + semua karakter dasar + merge.

        Spasi & newline dijamin ada di vocab (bisa muncul sebagai pre-token
        mandiri, mis. satu spasi setelah <ASST> pada prompt).
        """
        specials = list(SPECIAL_TOKENS)
        chars = {"\n", " "}
        for t in texts:
            chars.update(t)
        # SEMUA karakter teks masuk vocab dasar. Jangan mengecualikan huruf
        # yang kebetulan muncul di string token spesial ("U" dari <USER> dst.)
        # — itu justru menghapus huruf kapital dari vocab (bug yang ditemukan
        # saat prepare v3 pertama). Tabrakan tidak mungkin terjadi: token
        # spesial multi-karakter, karakter dasar tunggal, dan hasil merge yang
        # sama dengan string spesial tetap ditolak oleh `seen` di bawah.
        base = sorted(chars)
        n_merges = max(0, vocab_size - len(specials) - len(base))
        merges = bpe.train(texts, n_merges, log_every=log_every)

        # simbol merge bisa bertabrakan (mis. ("a","bc") dan ("ab","c")
        # sama-sama menghasilkan "abc", atau hasilnya "<PAD>") -> kemunculan
        # pertama yang menang; token spesial tidak pernah tertimpa karena
        # _split_specials selalu mencocokkannya lebih dulu.
        itos = specials + base
        seen = set(itos)
        for a, b in merges:
            s = a + b
            if s not in seen:
                seen.add(s)
                itos.append(s)
        stoi = {s: i for i, s in enumerate(itos)}
        special_ids = {s: i for i, s in enumerate(specials)}
        return cls(itos, stoi, merges, special_ids)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        if v.get("version") != VOCAB_VERSION:
            raise SystemExit(
                f"{path} bukan vocab v3 (BPE). Jalankan: python scripts/prepare.py")
        return cls(v["itos"], v["stoi"], v["merges"], v["special"])

    def payload(self) -> dict:
        """Representasi untuk disimpan di dalam checkpoint."""
        return {"itos": self.itos, "stoi": self.stoi,
                "merges": [list(m) for m in self.merges],
                "special": self.special_ids}

    @classmethod
    def from_payload(cls, d: dict) -> "Tokenizer":
        return cls(d["itos"], d["stoi"], d["merges"], d["special"])

    def save(self, path, meta=None):
        payload = {"version": VOCAB_VERSION}
        payload.update(self.payload())
        if meta:
            payload["meta"] = meta
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)

    # ---------------- inti ----------------
    def _split_specials(self, text: str):
        """Yield ("special", id) atau ("text", potongan) berurutan."""
        i, n = 0, len(text)
        while i < n:
            for s in self._specials:
                if text.startswith(s, i):
                    yield "special", self.special_ids[s]
                    i += len(s)
                    break
            else:
                j = i
                while j < n and not any(text.startswith(s, j) for s in self._specials):
                    j += 1
                yield "text", text[i:j]
                i = j

    def encode(self, text: str, strict: bool = False) -> list[int]:
        """Teks -> id token. Token spesial dikenali lebih dulu.

        strict=True  -> ValueError kalau ada karakter di luar vocab
                        (dipakai saat menyiapkan data: kegagalan harus terlihat).
        strict=False -> karakter asing (mis. emoji yang diketik user) jadi <UNK>,
                        dan dilaporkan lewat unknown_chars().
        """
        ids, unknown = [], []
        for kind, piece in self._split_specials(text):
            if kind == "special":
                ids.append(piece)
                continue
            for c in piece:
                if c not in self.stoi:
                    unknown.append(c)
            for pt in bpe.pretokenize(piece):
                ids.extend(bpe.encode_pretoken(pt, self.ranks, self.stoi,
                                               self.unk_id, self._cache))
        if unknown and strict:
            raise ValueError(f"karakter di luar vocab: {sorted(set(unknown))}")
        return ids

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))

    def unknown_chars(self, text: str) -> list[str]:
        """Karakter teks yang tidak terwakili di vocab (jadi <UNK> saat chat)."""
        stripped = text
        for s in self._specials:
            stripped = stripped.replace(s, "")
        return sorted({c for c in stripped if c not in self.stoi})

    # ---------------- format instruksi (sama dengan v2) ----------------
    def encode_prompt(self, user_text: str) -> list[int]:
        """`<USER> pertanyaan <END> <ASST> ` — persis format yang dipakai training."""
        space = self.stoi[" "]
        return ([self.special_ids[USER]] + self.encode(" " + user_text.strip())
                + [self.special_ids[END], self.special_ids[ASST], space])

    def encode_example(self, user_text: str, assistant_text: str, max_len=None):
        """`<USER> q <END> <ASST> a <END>` -> (x, y, mask) siap training.

        mask bernilai 1 hanya di posisi token jawaban, 0 di pertanyaan dan
        padding — loss hanya dihitung di jawaban.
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
    def user_id(self):
        return self.special_ids[USER]

    @property
    def vocab_size(self):
        return len(self.itos)

    def __len__(self):
        return len(self.itos)

    def __repr__(self):
        return (f"Tokenizer(vocab={self.vocab_size}, merges={len(self.merges)}, "
                f"specials={list(self.special_ids)})")
