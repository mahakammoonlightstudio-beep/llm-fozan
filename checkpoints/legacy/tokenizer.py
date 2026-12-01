"""
tokenizer.py — Tahap 1: Tokenizer Fozan

Sistem yang mengubah teks -> token (encode) dan token -> teks (decode).
Karena dataset masih kecil (±14KB), token-level terbaik adalah char-level:
vocab hanya 80-an karakter, tidak ada kata "OOV", dan model kecil mudah belajar.

Pemakaian:
  from tokenizer import Tokenizer
  tok = Tokenizer.load("data/vocab.json")      # muat vocab hasil prepare.py
  ids = tok.encode("Halo, Fozan!")
  teks = tok.decode(ids)                       # kembali jadi teks

Atau bangun vocab baru dari teks:
  tok = Tokenizer.build(["teks a", "teks b"])
  tok.save("data/vocab.json")
"""
import json


class Tokenizer:
    """Tokenizer char-level untuk Fozan."""

    def __init__(self, itos, stoi):
        self.itos = list(itos)
        self.stoi = dict(stoi)

    # ---- bangun & simpan ----
    @classmethod
    def build(cls, texts, extra_chars=""):
        """Bangun vocab dari daftar string teks (+ karakter ekstra opsional)."""
        chars = sorted(set("".join(texts)) | set(extra_chars))
        if "\n" not in chars:
            chars.append("\n")
        itos = chars
        stoi = {c: i for i, c in enumerate(itos)}
        return cls(itos, stoi)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos, "stoi": self.stoi}, f,
                      ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return cls(v["itos"], v["stoi"])

    # ---- inti tokenizer ----
    def encode(self, text):
        """Teks -> daftar token (id integer)."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        """Daftar token -> teks."""
        return "".join(self.itos[i] for i in ids)

    def encode_with_markers(self, user, assistant):
        """Encode satu contoh instruksi:
        <USER> pertanyaan <END> <ASST> jawaban <END>"""
        from prepare import USER_OPEN, ASST_OPEN, END
        return self.encode(f"{USER_OPEN} {user} {END} {ASST_OPEN} {assistant} {END}")

    @property
    def vocab_size(self):
        return len(self.itos)

    def __len__(self):
        return len(self.itos)
