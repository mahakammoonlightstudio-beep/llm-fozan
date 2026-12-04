"""
tools/bench_bpe.py — ukur BPE subword vs char-level secara jujur.

Membandingkan pipeline token yang sama dengan dua tokenizer:

  * v3: BPE dari data/prepared/vocab.json (dipakai model fozan_mini.pt),
  * char-level ala v2: dibangun on-the-fly dari teks dataset yang sama.

Yang diukur (bobot model TIDAK mempengaruhi waktu, jadi model char-level
cukup bobot acak dengan arsitektur yang sama):

  1. jumlah token per contoh (kompresi),
  2. waktu forward satu batch SFT (dynamic padding, batch 12),
  3. waktu menghasilkan jawaban UTUH yang sama (greedy, berhenti di <END>),
  4. waktu encode + decode tokenizer murni.

Pemakaian:
  python tools/bench_bpe.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.config import (  # noqa: E402
    DATASET_DIR, SPECIAL_TOKENS, UNK, VOCAB_FILE, ModelConfig,
)
from fozan.data import load_examples, pad_batch  # noqa: E402
from fozan.model import FozanGPT  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402


class CharTokenizer:
    """Tokenizer char-level minimal (ala v2) untuk pembanding."""

    def __init__(self, texts):
        specials = list(SPECIAL_TOKENS)   # v2: PAD/USER/ASST/END (4)
        chars = {"\n", " "}
        for t in texts:
            chars.update(t)
        self.itos = specials + sorted(chars)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.special_ids = {s: i for i, s in enumerate(specials)}
        self.unk_id = None

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    @property
    def vocab_size(self):
        return len(self.itos)

    @property
    def pad_id(self):
        return self.special_ids["<PAD>"]

    def encode_prompt(self, q):
        return ([self.special_ids["<USER>"]] + self.encode(" " + q.strip())
                + [self.special_ids["<END>"], self.special_ids["<ASST>"]]
                + [self.stoi[" "]])

    def encode_example(self, q, a):
        q_ids = self.encode_prompt(q)
        a_ids = self.encode(a.strip()) + [self.special_ids["<END>"]]
        full = q_ids + a_ids
        x, y = full[:-1], full[1:]
        mask = [0] * (len(q_ids) - 1) + [1] * len(a_ids)
        return x, y, mask


def bench(fn, n=9):
    """Median & min dari n putaran (ABBA tidak perlu: satu mesin, satu proses)."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2], times[0]


def main():
    if not VOCAB_FILE.exists():
        raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
    torch.manual_seed(1337)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    tok_bpe = Tokenizer.load(VOCAB_FILE)
    pairs = load_examples()

    texts = [u for u, _ in pairs] + [a for _, a in pairs]
    tok_char = CharTokenizer(texts)
    cfg = ModelConfig(vocab_size=tok_char.vocab_size)
    model_char = FozanGPT(cfg).eval()
    model_bpe, _, _ = (lambda: (FozanGPT(
        ModelConfig(vocab_size=tok_bpe.vocab_size)).eval(), None, None))()

    # ---------------- 1. kompresi ----------------
    lens_bpe = [len(tok_bpe.encode_example(u, a)[0]) + 1 for u, a in pairs]
    lens_char = [len(tok_char.encode_example(u, a)[0]) + 1 for u, a in pairs]
    avg_bpe = sum(lens_bpe) / len(lens_bpe)
    avg_char = sum(lens_char) / len(lens_char)

    # ---------------- 2. forward SFT batch 12 ----------------
    def to_items(tok, pairs):
        items = []
        for u, a in pairs:
            x, y, m = tok.encode_example(u, a)
            items.append({"x": x, "y": y, "m": m, "len": len(x)})
        return sorted(items, key=lambda d: d["len"])

    items_bpe = to_items(tok_bpe, pairs)
    items_char = to_items(tok_char, pairs)
    batch_bpe = pad_batch(items_bpe[-12:], tok_bpe.pad_id)
    batch_char = pad_batch(items_char[-12:], tok_char.pad_id)

    def fwd(model, batch):
        with torch.inference_mode():
            model(batch[0], batch[1], loss_mask=batch[2])

    f_bpe, _ = bench(lambda: fwd(model_bpe, batch_bpe))
    f_char, _ = bench(lambda: fwd(model_char, batch_char))

    # ---------------- 3. jawaban utuh (greedy, sampai <END>) ----------------
    q = "Siapa kamu?"
    target = "Aku Fozan, asisten kecil berbahasa Indonesia yang dilatih dari nol."
    n_tok_bpe = len(tok_bpe.encode(target)) + 1
    n_tok_char = len(tok_char.encode(target)) + 1

    def gen_full(model, tok, n_max):
        prompt = tok.encode_prompt(q)
        idx = torch.tensor([prompt])
        stop = (tok.special_ids["<END>"], tok.special_ids["<ASST>"],
                tok.special_ids["<USER>"], tok.special_ids["<PAD>"])
        with torch.inference_mode():
            model.generate(idx, max_new_tokens=n_max, temperature=0.01,
                           top_k=1, stop_tokens=stop)

    g_bpe, _ = bench(lambda: gen_full(model_bpe, tok_bpe, n_tok_bpe + 4), n=7)
    g_char, _ = bench(lambda: gen_full(model_char, tok_char, n_tok_char + 4), n=7)

    # ---------------- 4. encode/decode tokenizer murni ----------------
    sample = " ".join(a for _, a in pairs[:40])
    e_bpe, _ = bench(lambda: tok_bpe.encode(sample))
    e_char, _ = bench(lambda: tok_char.encode(sample))
    ids_bpe = tok_bpe.encode(sample)
    d_bpe, _ = bench(lambda: tok_bpe.decode(ids_bpe))
    d_char, _ = bench(lambda: tok_char.decode(tok_char.encode(sample)))

    print("Benchmark: BPE subword (v3) vs char-level (ala v2)")
    print(f"  contoh           : {len(pairs)} | teks jawaban uji: {len(target)} karakter")
    print(f"  vocab            : BPE {tok_bpe.vocab_size} vs char {tok_char.vocab_size}")
    print()
    print(f"  token/contoh     : BPE {avg_bpe:5.1f} vs char {avg_char:5.1f} "
          f"-> kompresi {avg_char / avg_bpe:.2f}x")
    print(f"  forward batch 12 : BPE {f_bpe * 1000:7.1f} ms vs char {f_char * 1000:7.1f} ms "
          f"-> {f_char / f_bpe:.2f}x lebih cepat")
    print(f"  jawaban utuh     : BPE {g_bpe * 1000:7.1f} ms ({n_tok_bpe} tok) vs "
          f"char {g_char * 1000:7.1f} ms ({n_tok_char} tok) "
          f"-> {g_char / g_bpe:.2f}x lebih cepat")
    print(f"  encode tokenizer : BPE {e_bpe * 1000:7.2f} ms vs char {e_char * 1000:7.2f} ms "
          f"(per {len(sample)} karakter)")
    print(f"  decode tokenizer : BPE {d_bpe * 1000:7.2f} ms vs char {d_char * 1000:7.2f} ms")
    print()
    print("Catatan jujur: angka ini diukur di mesin ini, bobot acak untuk model")
    print("char-level (waktu tidak bergantung isi bobot). Waktu absolut berubah")
    print("antar sesi (power/thermal); yang stabil adalah RASIONYA.")


if __name__ == "__main__":
    main()
