"""
tools/overfit_test.py — uji arsitektur: bisakah model MENGHAFAL 12 contoh?

Rekomendasi standar untuk model kecil: kalau model tidak bisa overfit satu
batch kecil, masalahnya ada di arsitektur / tokenizer / mask — bukan di
jumlah data. Tes ini:

  * memakai bobot ACAK (tidak memuat dan tidak menimpa checkpoint apa pun),
  * melatih 12 contoh (bisa diubah) selama --steps,
  * decode greedy, lalu membandingkan jawabannya dengan jawaban asli,
  * PASS kalau loss akhir < 0.2 dan >= 80% jawaban persis sama.

Kalau tes ini FAIL, jangan menambah data/epoch dulu: cek mask, posisi, dan
tokenizer (lihat pesan per contoh yang tidak cocok).

Pemakaian:
  python tools/overfit_test.py
  python tools/overfit_test.py --examples 20 --steps 600
  python tools/overfit_test.py --min-match 1.0
"""
from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.chat import generate_answer  # noqa: E402
from fozan.config import VOCAB_FILE, ModelConfig  # noqa: E402
from fozan.data import encode_examples, load_examples, pad_batch  # noqa: E402
from fozan.model import FozanGPT  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    build_optimizer, build_scheduler, configure_threads,
)


def main():
    ap = argparse.ArgumentParser(description="Uji overfit satu batch")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-match", type=float, default=0.8,
                    help="fraksi jawaban yang harus persis sama")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if not VOCAB_FILE.exists():
        raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
    torch.manual_seed(args.seed)
    configure_threads(args.threads)

    tok = Tokenizer.load(VOCAB_FILE)
    pairs = load_examples()[:args.examples]
    items = encode_examples(pairs, tok, ModelConfig(
        vocab_size=tok.vocab_size).block_size)
    x, y, mask = pad_batch(items, tok.pad_id)
    model = FozanGPT(ModelConfig(vocab_size=tok.vocab_size))
    model.train()

    print(f"[Overfit] {len(pairs)} contoh | {x.shape[0]} x {x.shape[1]} token | "
          f"{model.num_params():,} params | {args.steps} langkah | lr {args.lr:g}")
    print(f"[Overfit] loss hanya di token jawaban (mask {int(mask.sum())} token)\n")

    opt = build_optimizer(model, args.lr, weight_decay=0.0)
    sched = build_scheduler(opt, args.steps, warmup_fraction=0.05)
    last = best = float("inf")
    for step in range(1, args.steps + 1):
        _, loss = model(x, y, loss_mask=mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last = float(loss.detach())
        best = min(best, last)
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step:4d}/{args.steps} | loss {last:.4f} | "
                  f"lr {sched.get_last_lr()[0]:.2e}")

    # ---- decode greedy dan bandingkan ----
    model.eval()
    exact, sim_total, bad = 0, 0.0, []
    for user, target in pairs:
        answer = generate_answer(
            model, tok, user, temperature=0.01, top_k=1, top_p=1.0,
            repetition_penalty=1.0, max_new_tokens=180)
        same = answer.strip().lower() == target.strip().lower()
        ratio = difflib.SequenceMatcher(
            None, answer.lower(), target.lower()).ratio()
        exact += same
        sim_total += ratio
        if not same:
            bad.append((user, target, answer, ratio))

    n = len(pairs)
    rate = exact / n
    print(f"\n[Overfit] loss akhir {last:.4f} (terbaik {best:.4f})")
    print(f"[Overfit] jawaban persis sama: {exact}/{n} ({rate * 100:.0f}%) | "
          f"kemiripan rata-rata {sim_total / n * 100:.0f}%")
    for user, target, answer, ratio in bad[:5]:
        print(f"  - {user}\n    target: {target}\n    model : {answer}"
              f"  (mirip {ratio * 100:.0f}%)")

    ok = best < 0.2 and rate >= args.min_match
    print(f"\n[{'PASS' if ok else 'FAIL'}] model bisa menghafal batch kecil "
          f"(loss < 0.2 dan persis >= {args.min_match * 100:.0f}%)")
    if not ok:
        print("  -> Jangan tambah data/epoch dulu. Ini tanda bug arsitektur, "
              "mask, posisi, atau tokenizer.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
