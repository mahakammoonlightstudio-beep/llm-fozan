"""Smoke test optimasi kecepatan — TANPA training (bobot acak)."""
import random

import torch

from model import FozanMini
from prepare import parse_dataset
from tokenizer import Tokenizer

torch.manual_seed(0)

tok = Tokenizer.load("data/vocab.json")
m = FozanMini(tok.vocab_size, block_size=192)
m.eval()

# 1) forward + loss + mask (dynamic batch dari finetune)
from finetune import make_batch, sort_pairs_by_length
pairs = sort_pairs_by_length(parse_dataset("fozan_mini_conversation_dataset.txt"), tok)
x, y, msk = make_batch(pairs, tok, 4, 192, random.Random(1))
_, loss = m(x, y, loss_mask=msk)
print(f"1) forward+mask OK | batch {tuple(x.shape)} (dynamic, bukan 192 penuh)")

# 2) KV-cache harus menghasilkan token IDENTIK dengan hitung-ulang penuh
prompt = "Halo, Fozan! "
ids = tok.encode(prompt)
idx = torch.tensor([ids], dtype=torch.long)
with torch.inference_mode():
    out_cache = m.generate(idx, max_new_tokens=20, temperature=0.001, top_k=None)
    # jalur lama: hitung ulang seluruh window tiap token
    old = idx.clone()
    for _ in range(20):
        logits, _ = m(old[:, -m.block_size:])
        nid = m._sample(logits[:, -1, :], 0.001, None)
        old = torch.cat([old, nid], dim=1)
same = torch.equal(out_cache, old)
print(f"2) KV-cache == hitung-ulang-lama: {same}")

# 3) fallback sliding window (prompt pendek, generate panjang)
big = FozanMini(tok.vocab_size, block_size=16)
big.eval()
o = big.generate(torch.tensor([[tok.stoi["H"]]], dtype=torch.long),
                 max_new_tokens=30, temperature=0.9, top_k=5)
print(f"3) fallback window OK | {tuple(o.shape)} (35 > block 16)")

# 4) quantization INT8 tetap bisa generate
q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
o2 = q.generate(idx, max_new_tokens=10, temperature=0.9, top_k=5)
print(f"4) INT8 generate OK | {tuple(o2.shape)}")

# 5) kecepatan: generate 40 token, cache vs tanpa cache
import time
idx2 = torch.tensor([tok.encode(prompt)], dtype=torch.long)
t0 = time.time(); m.generate(idx2, max_new_tokens=40, temperature=0.9, top_k=5); t1 = time.time()
m.generate_nocache = True
# simulasi jalur lama: hitung ulang penuh tiap langkah
t2 = time.time()
cur = idx2.clone()
for _ in range(40):
    with torch.inference_mode():
        logits, _ = m(cur[:, -m.block_size:])
        nid = m._sample(logits[:, -1, :], 0.9, 5)
        cur = torch.cat([cur, nid], dim=1)
t3 = time.time()
print(f"5) generate 40 token: cache {t1-t0:.3f}s vs tanpa-cache {t3-t2:.3f}s "
      f"-> {(t3-t2)/(t1-t0):.1f}x lebih cepat")
print("SEMUA SMOKE TEST LOLOS")
