"""
tests/smoke_test.py (v3) — tes asap TANPA training penuh.

Menggunakan vocab kecil yang dilatih on-the-fly (bukan vocab.json), jadi tes
tetap jalan bahkan sebelum prepare.py dipanggil. Yang diuji:

  1-2   BPE: pretokenize, merge, round-trip encode/decode
  3     token spesial jadi SATU token
  4     format prompt & mask jawaban benar
  5     karakter asing -> <UNK>, strict -> ValueError, unknown_chars melapor
  6     cache encode konsisten
  7     save/load tokenizer round-trip
  8     ModelConfig, profil tepat 1.000.142 parameter, from_dict
  9     forward menghasilkan loss skalar; mask nol -> loss nol
  10    generate deterministik saat greedy & berhenti di stop token
  11    KV-cache konsisten dengan hitung penuh
  12    split_examples deterministik; setiap contoh terbagi tepat sekali
  13    epoch_batches menutupi setiap contoh tepat satu kali per epoch
  14    encode_examples menolak contoh terlalu panjang dengan pesan jelas
  15    pad_batch: dynamic padding benar
  16    kompresi BPE: teks pendek dengan kata umum lebih pendek dari char-level

Pemakaian:
  python tests/smoke_test.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.bpe import encode_pretoken, pretokenize  # noqa: E402
from fozan.config import SPECIAL_TOKENS, UNK, ModelConfig  # noqa: E402
from fozan.data import (  # noqa: E402
    epoch_batches, encode_examples, pad_batch, split_examples,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((name, False, str(exc)))
        print(f"  [FAIL] {name}: {exc}")


# ---------------------------------------------------------------- vocab mini
TEXTS = [
    "Halo! Aku Fozan, asisten kecil berbahasa Indonesia yang dilatih dari nol.",
    "Aku bisa ngobrol, menjelaskan istilah, merangkum teks, dan menerjemahkan kata.",
    "Apa itu machine learning? Machine learning adalah cara membuat komputer "
    "belajar dari data dan contoh, bukan diatur aturannya satu per satu.",
    "Aku tidak bisa membuka situs atau mengecek berita. Maaf ya!",
    "Selamat pagi! Semoga harimu lancar. Ada yang bisa kubantu?",
    "Terima kasih banyak bantuannya, Fozan. Sama-sama, senang bisa membantu!",
] * 6


def build_tok():
    return Tokenizer.build(TEXTS, vocab_size=300)


# ---------------------------------------------------------------- tes
def t_pretokenize():
    parts = pretokenize(" Halo, kamu!")
    assert parts == [" Halo", ",", " kamu", "!"], parts


def t_bpe_roundtrip():
    tok = build_tok()
    s = "Aku bisa merangkum teks panjang jadi pendek."
    ids = tok.encode(s)
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == s, f"round-trip beda: {tok.decode(ids)!r}"


def t_specials_single():
    tok = build_tok()
    for s in SPECIAL_TOKENS:
        assert s in tok.stoi
    ids = tok.encode("<USER> halo <PAD> <ASST> hai <UNK> <END>")
    for s in SPECIAL_TOKENS:
        assert tok.special_ids[s] in ids, f"{s} tidak terdeteksi sebagai token"


def t_prompt_and_mask():
    tok = build_tok()
    x, y, mask = tok.encode_example("Siapa kamu?", "Aku Fozan!")
    # mask 1 hanya di posisi jawaban; jumlah 1 = jumlah token jawaban + END
    q = tok.encode_prompt("Siapa kamu?")
    a = tok.encode("Aku Fozan!") + [tok.end_id]
    assert len(x) == len(y) == len(mask)
    assert len(q) + len(a) == len(x) + 1
    assert mask[: len(q) - 1] == [0] * (len(q) - 1)
    assert mask[len(q) - 1:] == [1] * len(a)
    # y = x digeser satu: y[i] == full[i+1]
    full = q + a
    assert x == full[:-1] and y == full[1:]


def t_unk_and_strict():
    tok = build_tok()
    ids = tok.encode("halo \U0001F600!")
    assert tok.unk_id in ids
    assert "\U0001F600" in tok.unknown_chars("halo \U0001F600!")
    try:
        tok.encode("halo \U0001F600!", strict=True)
    except ValueError:
        pass
    else:
        raise AssertionError("strict=True harus ValueError")


def t_cache_consistent():
    tok = build_tok()
    s = "Aku bisa menjelaskan istilah sulit dengan sederhana."
    a = tok.encode(s)
    tok._cache.clear()
    b = tok.encode(s)
    assert a == b


def t_save_load():
    tok = build_tok()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "vocab.json"
        tok.save(p, meta={"tes": True})
        tok2 = Tokenizer.load(p)
        s = "<USER> halo <END> <ASST> hai <END>"
        assert tok.encode(s) == tok2.encode(s)
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["version"] == 3


def t_model_config():
    cfg = ModelConfig(vocab_size=100)
    assert cfg.head_dim == 26 and cfg.hidden_dim == 280
    d = cfg.to_dict()
    d["key_asing"] = "dibuang"
    cfg2 = ModelConfig.from_dict(d)
    assert cfg2.vocab_size == 100 and cfg2.layers == 7
    # Profil rilis: 7 layer, dim 104, vocab BPE 1536. Kalau angka ini berubah,
    # docstring config dan nama "1 juta parameter" harus ikut diperbarui.
    full = ModelConfig(vocab_size=1536)
    assert FozanGPT(full).num_params() == 1_000_142


def t_forward_loss():
    tok = build_tok()
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, layers=2)
    model = FozanGPT(cfg)
    x, y, m = tok.encode_example("Halo?", "Hai!")
    # kecilkan sampai muat block_size
    x, y, m = x[:63], y[:63], m[:63]
    logits, loss = model(torch.tensor([x]), torch.tensor([y]),
                         loss_mask=torch.tensor([m], dtype=torch.float))
    assert logits.shape == (1, len(x), tok.vocab_size)
    assert loss.dim() == 0 and torch.isfinite(loss)
    zeros = torch.zeros_like(torch.tensor([m], dtype=torch.float))
    _, loss0 = model(torch.tensor([x]), torch.tensor([y]), loss_mask=zeros)
    assert float(loss0.detach()) == 0.0, "mask nol harus menghasilkan loss nol"


def t_generate_greedy_and_stop():
    tok = build_tok()
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, layers=2)
    model = FozanGPT(cfg).eval()
    x = tok.encode_prompt("Halo?")
    idx = torch.tensor([x])
    stop = (tok.end_id, tok.asst_id, tok.user_id, tok.pad_id)
    outs = [model.generate(idx, max_new_tokens=10,
                           temperature=0.01, top_k=1, stop_tokens=stop)
            for _ in range(2)]
    assert outs[0].equal(outs[1]), "greedy harus deterministik"
    with torch.inference_mode():
        logits, _, _ = model.forward(idx, return_kv=True)
        first = int(torch.argmax(logits[0, -1]))
        g = model.generate(idx, max_new_tokens=10,
                           temperature=0.01, top_k=1, stop_tokens=(first,))
        assert g.shape[1] == idx.shape[1], (
            "berhenti di stop token = tidak menambah token apa pun")


def t_kv_cache_consistency():
    tok = build_tok()
    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, layers=2)
    model = FozanGPT(cfg).eval()
    x, y, _ = tok.encode_example(
        "Jelaskan apa itu machine learning dengan sederhana?",
        "Machine learning adalah cara membuat komputer belajar dari data dan "
        "contoh, bukan diatur aturannya satu per satu.")
    x = x[:50]
    k = len(x) // 2
    assert 0 < k < len(x)
    with torch.inference_mode():
        full, _, _ = model.forward(torch.tensor([x]), return_kv=True)
        # prefill paruh pertama (causal) harus identik dengan forward penuh
        part, _, kv = model.forward(torch.tensor([x[:k]]), return_kv=True)
        torch.testing.assert_close(part, full[:, :k], rtol=1e-4, atol=1e-4)
        # decode SATU token per langkah (kontrak generate) harus identik
        steps = []
        for t in x[k:]:
            nxt, _, kv = model.forward(torch.tensor([[t]]), past=kv,
                                       return_kv=True)
            steps.append(nxt)          # (1, 1, vocab)
        inc = torch.cat(steps, dim=1)  # (1, len(x)-k, vocab)
        torch.testing.assert_close(inc, full[:, k:], rtol=1e-4, atol=1e-4)


def t_split_deterministic():
    pairs = [(f"q{i}", f"a{i}") for i in range(50)]
    a = split_examples(pairs)
    b = split_examples(pairs)
    assert a == b
    train, val = a
    assert len(train) + len(val) == 50
    assert set(map(tuple, train)) & set(map(tuple, val)) == set()


def t_epoch_batches_coverage():
    tok = build_tok()
    pairs = [(f"Siapa nomor {i}?", f"Nomor {i}.") for i in range(20)]
    items = encode_examples(pairs, tok, 256)
    import random
    rng = random.Random(0)
    seen = 0
    for x, y, m in epoch_batches(items, 5, rng, tok.pad_id):
        seen += x.shape[0]
    assert seen == len(items), "satu epoch harus memuat semua contoh"


def t_encode_examples_rejects_long():
    tok = build_tok()
    try:
        encode_examples([("q", "a " * 500)], tok, 64)
    except SystemExit as exc:
        assert "konteks" in str(exc)
    else:
        raise AssertionError("harus SystemExit untuk contoh terlalu panjang")


def t_pad_batch():
    items = [{"x": [1, 2, 3], "y": [2, 3, 4], "m": [0, 1, 1], "len": 3},
             {"x": [5, 6], "y": [6, 7], "m": [0, 1], "len": 2}]
    x, y, m = pad_batch(items, pad_id=0)
    assert x.shape == (2, 3)
    assert x[1].tolist() == [5, 6, 0]
    assert m[1].tolist() == [0.0, 1.0, 0.0]


def t_bpe_compression():
    tok = build_tok()
    s = "Aku bisa menjelaskan istilah dengan sederhana, selamat pagi!"
    n_bpe = len(tok.encode(s))
    n_char = len(s)
    assert n_bpe < n_char * 0.75, (
        f"BPE {n_bpe} token vs char {n_char} — kompresi terlalu buruk")


def main():
    torch.manual_seed(0)
    print("Smoke test Fozan v3 (BPE + transformer)\n")
    check("1   pretokenize: spasi melekat ke kata", t_pretokenize)
    check("2   BPE round-trip encode/decode", t_bpe_roundtrip)
    check("3   token spesial jadi SATU token", t_specials_single)
    check("4   format prompt & mask jawaban", t_prompt_and_mask)
    check("5   <UNK> untuk karakter asing + strict", t_unk_and_strict)
    check("6   cache encode konsisten", t_cache_consistent)
    check("7   save/load tokenizer", t_save_load)
    check("8   ModelConfig & profil 1 juta parameter", t_model_config)
    check("9   forward loss skalar; mask nol = loss nol", t_forward_loss)
    check("10  generate greedy deterministik + stop", t_generate_greedy_and_stop)
    check("11  KV-cache konsisten dengan forward penuh", t_kv_cache_consistency)
    check("12  split_examples deterministik & disjoin", t_split_deterministic)
    check("13  epoch_batches menutup semua contoh", t_epoch_batches_coverage)
    check("14  encode_examples menolak contoh panjang", t_encode_examples_rejects_long)
    check("15  pad_batch dynamic padding", t_pad_batch)
    check("16  kompresi BPE < 0.75x char", t_bpe_compression)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tes lolos")
    if n_fail:
        raise SystemExit(1)
    print("Semua sehat. Lanjut: python scripts/prepare.py")


if __name__ == "__main__":
    main()
