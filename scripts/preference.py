"""
scripts/preference.py — Tahap 5b (opsional): Preference Tuning mini (DPO).

Tahap ini jalan SETELAH SFT (scripts/finetune.py). Model belajar dari
pasangan (dipilih, ditolak): jawaban asli dataset vs jawaban contoh lain
yang tidak nyambung. Loss DPO memperbesar margin preferensinya relatif ke
model referensi (salinan beku hasil SFT).

Struktur:
  * Checkpoint SFT TIDAK ditimpa — hasil disimpan ke checkpoints/fozan_dpo.pt.
  * LR kecil (5e-5) & epoch sedikit: menggeser preferensi, bukan melatih ulang.
  * Probe greedy dipakai sebagai rem: kalau skor probe memburuk setelah DPO,
    tetap disimpan (untuk dibandingkan) tapi diperingatkan — SFT tetap aman.
  * `acc` = fraksi pasangan dengan margin positif; sehat bila naik konsisten.

Pemakaian:
  python scripts/preference.py
  python scripts/preference.py --epochs 8 --beta 0.1 --max-pairs 120
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.config import CKPT_DIR, MODEL_CKPT  # noqa: E402
from fozan.data import (  # noqa: E402
    load_examples, pad_batch, split_examples,
)
from fozan.dpo import build_pairs, dpo_loss  # noqa: E402
from fozan.probes import score_probes  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    build_optimizer, build_scheduler, configure_threads, load_checkpoint,
    plan_steps, save_checkpoint,
)


def encode_pairs(pairs, tok, block_size):
    """Encode dua sisi pasangan SEKALIGUS; pasangan dibuang kalau salah satu
    sisi kepanjangan (indeks chosen & rejected harus selalu sejajar)."""
    chosen, rejected = [], []
    for p in pairs:
        xc, yc, mc = tok.encode_example(p["prompt"], p["chosen"])
        xr, yr, mr = tok.encode_example(p["prompt"], p["rejected"])
        if len(xc) > block_size or len(xr) > block_size:
            continue
        chosen.append({"x": xc, "y": yc, "m": mc, "len": len(xc)})
        rejected.append({"x": xr, "y": yr, "m": mr, "len": len(xr)})
    return chosen, rejected


def main():
    ap = argparse.ArgumentParser(description="Preference tuning (DPO) Fozan")
    ap.add_argument("--ckpt", type=Path, default=MODEL_CKPT,
                    help="checkpoint hasil SFT (referensi & titik awal)")
    ap.add_argument("--out", type=Path, default=CKPT_DIR / "fozan_dpo.pt")
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=4,
                    help="pasangan per langkah (2x ini jumlah sekuens)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = semua")
    ap.add_argument("--probe-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    configure_threads(args.threads)

    model, tok, _ = load_checkpoint(args.ckpt)
    ref, _, _ = load_checkpoint(args.ckpt)   # salinan beku = model referensi
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    train_pairs, _ = split_examples(load_examples())
    pairs = build_pairs(train_pairs, seed=args.seed)
    if args.max_pairs > 0:
        pairs = pairs[:args.max_pairs]

    chosen_items, rejected_items = encode_pairs(pairs, tok, model.cfg.block_size)
    if not chosen_items:
        raise SystemExit("tidak ada pasangan yang bisa di-encode")

    per_epoch = max(1, math.ceil(len(chosen_items) / max(args.batch, 1)))
    steps, step_note = plan_steps(per_epoch, args.epochs, 0)
    rng = random.Random(args.seed)

    print(f"[DPO] base: {args.ckpt.name} | pasangan {len(chosen_items)} "
          f"(chosen = jawaban asli, rejected = jawaban nyasar)")
    print(f"[DPO] {steps} langkah ({step_note}) | batch {args.batch} pasangan "
          f"| beta {args.beta} | lr {args.lr} | ref beku")

    base_probe = score_probes(model, tok)
    print(f"[DPO] probe awal: {base_probe['hits']}/{base_probe['total']} "
          f"({base_probe['score'] * 100:.0f}%)")

    opt = build_optimizer(model, args.lr, weight_decay=0.01)
    sched = build_scheduler(opt, steps, warmup_fraction=0.06)

    model.train()
    step, t0 = 0, time.time()
    for epoch in range(1, math.ceil(args.epochs) + 1):
        if step >= steps:
            break
        order = list(range(len(chosen_items)))
        rng.shuffle(order)
        ep_loss = ep_acc = ep_m = 0.0
        nb = 0
        for s in range(0, len(order), args.batch):
            if step >= steps:
                break
            idxs = order[s:s + args.batch]
            c = pad_batch([chosen_items[i] for i in idxs], tok.pad_id)
            r = pad_batch([rejected_items[i] for i in idxs], tok.pad_id)
            loss, met = dpo_loss(model, ref, c, r, beta=args.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += float(loss.detach())
            ep_acc += met["acc"]
            ep_m += met["margin"]
            nb += 1
        if nb:
            print(f"[DPO] epoch {epoch:3d} | step {step:4d}/{steps} | "
                  f"loss {ep_loss / nb:.4f} | acc {ep_acc / nb:.2f} | "
                  f"margin {ep_m / nb:+.3f} | {step / (time.time() - t0):.1f} steps/s")

        if args.probe_every > 0 and epoch % args.probe_every == 0:
            was = model.training
            model.eval()
            res = score_probes(model, tok)
            model.train(was)
            q, ans, ok = res["samples"][0]
            print(f"[DPO] probe {epoch:3d} | {res['hits']}/{res['total']} "
                  f"({res['score'] * 100:.0f}%) | \"{q}\" -> \"{ans[:50]}\"")

    model.eval()
    final_probe = score_probes(model, tok)
    save_checkpoint(
        args.out, model, tok,
        stage="dpo", beta=args.beta, epochs=args.epochs,
        base=str(args.ckpt), pairs=len(chosen_items), steps=step,
        probe_score=final_probe["score"], probe_hits=final_probe["hits"],
        probe_total=final_probe["total"],
        probe_score_base=base_probe["score"],
    )
    print(f"\n[DPO] selesai -> {args.out}")
    print(f"[DPO] probe: {base_probe['hits']}/{base_probe['total']} -> "
          f"{final_probe['hits']}/{final_probe['total']}")
    if final_probe["score"] < base_probe["score"]:
        print("[DPO] PERINGATAN: probe memburuk setelah DPO. Checkpoint SFT di "
              f"{args.ckpt} tidak tersentuh — bandingkan keduanya dengan "
              "scripts/evaluate.py --ckpt sebelum memilih.")
    print("Lanjut Tahap 5c: python scripts/reinforce.py  "
          "(atau evaluasi: python scripts/evaluate.py --ckpt checkpoints/fozan_dpo.pt)")


if __name__ == "__main__":
    main()
