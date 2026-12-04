"""
tools/overfit_test.py (v3) — uji arsitektur: hafalkan 12 contoh.

Kalau model TIDAK bisa menghafal 12 contoh kecil (loss < 0.2, jawaban persis),
itu tanda bug di mask/posisi/tokenizer — bukan kurang data. Kalau PASS,
arsitektur sehat dan masalahnya ada di jumlah contoh atau lama training.

Tidak menyentuh checkpoint sama sekali (bobot acak, permasalahan mainan).

Pemakaian:
  python tools/overfit_test.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.config import SPLIT_SEED, VOCAB_FILE, ModelConfig  # noqa: E402
from fozan.data import (  # noqa: E402
    encode_examples, epoch_batches, load_examples, sort_by_length,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.probes import LEAK_MARKERS  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import build_optimizer, build_scheduler  # noqa: E402


def main():
    if not VOCAB_FILE.exists():
        raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
    tok = Tokenizer.load(VOCAB_FILE)
    torch.manual_seed(1234)

    pairs = load_examples()
    rng = random.Random(SPLIT_SEED)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    sample = [pairs[i] for i in order[:12]]

    cfg = ModelConfig(vocab_size=tok.vocab_size)
    model = FozanGPT(cfg)
    items = sort_by_length(encode_examples(sample, tok, cfg.block_size))

    steps = 250
    opt = build_optimizer(model, lr=3e-3)
    sched = build_scheduler(opt, steps)
    print(f"[Overfit] hafalkan {len(items)} contoh | {model.num_params():,} params "
          f"| vocab {tok.vocab_size} | {steps} langkah")

    batches0 = epoch_batches(items, 4, rng, tok.pad_id)
    with torch.inference_mode():
        l0 = sum(float(model(x, y, loss_mask=m)[1]) for x, y, m in batches0)
    print(f"[Overfit] loss awal: {l0 / len(batches0):.4f}")

    final_loss = float("inf")
    b_iter = iter(epoch_batches(items, 4, rng, tok.pad_id))
    for step in range(steps):
        try:
            x, y, m = next(b_iter)
        except StopIteration:
            b_iter = iter(epoch_batches(items, 4, rng, tok.pad_id))
            x, y, m = next(b_iter)
        _, loss = model(x, y, loss_mask=m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 50 == 0:
            bs = epoch_batches(items, 4, rng, tok.pad_id)
            with torch.inference_mode():
                final_loss = sum(float(model(x, y, loss_mask=m)[1])
                                 for x, y, m in bs) / len(bs)
            print(f"[Overfit] step {step + 1:4d}/{steps} | train {final_loss:.4f}")

    model.eval()
    ok = 0
    print("\n[Overfit] jawaban model vs target:")
    for user, assistant in sample:
        x = tok.encode_prompt(user)
        idx = torch.tensor([x])
        stop = (tok.end_id, tok.asst_id, tok.user_id, tok.unk_id, tok.pad_id)
        # Jawaban meme bisa ~245 token; 48 token lama memotong target dan
        # membuat tes hafalan gagal secara tidak sah.
        need = max(16, len(tok.encode(assistant.strip())) + 8)
        out = model.generate(idx, max_new_tokens=min(cfg.block_size, need),
                             temperature=0.01, top_k=1, stop_tokens=stop)
        text = "".join(tok.itos[i] for i in out[0].tolist()[len(x):])
        text = text.split("\n", 1)[0].strip()
        target = assistant.strip()
        hit = text == target
        ok += hit
        print(f"  [{'PASS' if hit else 'FAIL'}] {user[:30]!r}")
        print(f"          target : {target[:70]}")
        print(f"          model  : {text[:70]}")
        leaked = any(m in text for m in LEAK_MARKERS)
        if leaked:
            print(f"          !! marker bocor di jawaban")

    print(f"\n[Overfit] hafalan persis: {ok}/12 | train loss akhir {final_loss:.4f}")
    if ok >= 10 and final_loss < 0.2:
        print("[Overfit] PASS — arsitektur sehat. Kalau hasil training buruk, "
              "masalahnya data/jadwal, bukan model.")
    else:
        print("[Overfit] FAIL — cari bug di mask/posisi/tokenizer sebelum "
              "menyalahkan data!")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
