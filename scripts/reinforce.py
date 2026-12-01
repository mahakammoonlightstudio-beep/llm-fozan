"""
scripts/reinforce.py — Tahap 5c (opsional): RL berbasis reward (gaya RAFT).

Ide "Reinforcement Fine-Tuning" versi lab: model menghasilkan banyak jawaban,
reward model memberi skor, lalu policy dioptimasi dari umpan balik itu
(PPO/GRPO). Versi CPU-jujur yang setara secara ide (RAFT / rejection-sampling
fine-tuning):

  1. SAMPEL: tiap pertanyaan dijawab K kali oleh model sendiri (temperature
     tinggi, jadi bervariasi).
  2. NILAI: tiap jawaban diberi skor reward rubric (fozan/reward.py).
  3. PILIH: hanya jawaban dengan reward terbaik (>= threshold) yang dipertahankan.
  4. LATIH: SFT singkat pada jawaban-jawaban pemenang itu -> policy bergeser
     ke arah reward tinggi. Ulangi jika mau (iterasi = episode tambahan).

Ini benar "belajar dari reward": gradient-nya tetap CE, tapi pemilihan data
dikendalikan reward. Yang tidak dipakai di sini: PPO penuh — butuh rollout
paralel + critic + GPU; di skala 735K param hanya menambah kerumitan.

Pemakaian:
  python scripts/reinforce.py
  python scripts/reinforce.py --ckpt checkpoints/fozan_dpo.pt --prompts 96
"""
from __future__ import annotations

import argparse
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

from fozan.chat import generate_answer  # noqa: E402
from fozan.config import CKPT_DIR, MODEL_CKPT  # noqa: E402
from fozan.data import (  # noqa: E402
    encode_examples, epoch_batches, fixed_batches, load_examples,
    sort_by_length, split_examples,
)
from fozan.probes import score_probes  # noqa: E402
from fozan.reward import score_answer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    configure_threads, load_checkpoint, plan_steps, run_training,
)


def sample_and_score(model, tok, prompts, samples, *, temperature=0.9,
                     top_k=40, top_p=0.9, rep=1.25, max_new_tokens=96):
    """K jawaban per pertanyaan -> [(prompt, jawaban, reward), ...] semua kandidat."""
    out = []
    t0 = time.time()
    for i, q in enumerate(prompts, 1):
        for _ in range(samples):
            ans = generate_answer(model, tok, q, temperature=temperature,
                                  top_k=top_k, top_p=top_p,
                                  repetition_penalty=rep,
                                  max_new_tokens=max_new_tokens)
            out.append((q, ans, score_answer(q, ans)))
        if i % 16 == 0 or i == len(prompts):
            speed = len(out) / max(time.time() - t0, 1e-9)
            print(f"[RL] sampling {i:3d}/{len(prompts)} pertanyaan "
                  f"({len(out)} jawaban, {speed:.1f} jawaban/s)")
    return out


def pick_winners(candidates, keep_top: int, threshold: float):
    """Per pertanyaan: simpan keep_top jawaban dengan reward tertinggi yang
    lolos threshold. Pertanyaan tanpa kandidat lolos -> dilewati (bukan dipaksa)."""
    best = {}
    for q, a, r in candidates:
        if r < threshold:
            continue
        best.setdefault(q, []).append((r, a))
    winners = []
    for q, items in best.items():
        items.sort(key=lambda ra: -ra[0])
        for r, a in items[:max(1, keep_top)]:
            if a.strip():
                winners.append((q, a, r))
    return winners


def main():
    ap = argparse.ArgumentParser(description="RL berbasis reward (RAFT) Fozan")
    ap.add_argument("--ckpt", type=Path, default=MODEL_CKPT,
                    help="checkpoint awal (hasil SFT, atau hasil DPO)")
    ap.add_argument("--out", type=Path, default=CKPT_DIR / "fozan_rl.pt")
    ap.add_argument("--prompts", type=int, default=64,
                    help="berapa pertanyaan train disampling")
    ap.add_argument("--samples", type=int, default=5,
                    help="K jawaban per pertanyaan")
    ap.add_argument("--keep-top", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=1.5,
                    help="reward minimum untuk lolos jadi data latih")
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--probe-every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    configure_threads(args.threads)

    model, tok, _ = load_checkpoint(args.ckpt)
    train_pairs, val_pairs = split_examples(load_examples())
    rng = random.Random(args.seed)

    prompts = [q for q, _ in train_pairs]
    rng.shuffle(prompts)
    prompts = prompts[:max(1, args.prompts)]

    print(f"[RL] base: {args.ckpt.name} | {len(prompts)} pertanyaan x "
          f"{args.samples} sampel | reward rubric [0, 3]")

    candidates = sample_and_score(model, tok, prompts, args.samples)
    mean_all = sum(r for _, _, r in candidates) / max(len(candidates), 1)
    winners = pick_winners(candidates, args.keep_top, args.threshold)
    mean_win = sum(r for _, _, r in winners) / max(len(winners), 1)
    print(f"[RL] reward rata-rata sampel  : {mean_all:.2f} "
          f"(dari {len(candidates)} jawaban)")
    print(f"[RL] lolos threshold {args.threshold}: {len(winners)} jawaban "
          f"dari {len(set(q for q, _, _ in winners))} pertanyaan "
          f"| reward rata-rata {mean_win:.2f}")
    if len(winners) < 12:
        raise SystemExit(
            "terlalu sedikit jawaban lolos — turunkan --threshold atau latih "
            "SFT/DPO lebih dulu (RL meniru yang sudah ada, bukan mengebom yang rusak)")
    if len(set(q for q, _, _ in winners)) < 8:
        print("[RL] PERINGATAN: pemenangnya menumpuk di sedikit pertanyaan; "
              "latih ulang bisa overfit ke prompt itu.")

    pairs = [(q, a) for q, a, _ in winners]
    items = sort_by_length(encode_examples(pairs, tok, model.cfg.block_size))
    val_items = sort_by_length(encode_examples(val_pairs, tok, model.cfg.block_size))

    per_epoch = max(1, -(-len(items) // args.batch))
    steps, step_note = plan_steps(per_epoch, args.epochs, 0)
    print(f"[RL] {len(items)} jawaban pemenang | {steps} langkah ({step_note}) "
          f"| lr {args.lr} | validasi {len(val_items)} contoh val")

    run_training(
        model=model, tokenizer=tok,
        make_epoch_batches=lambda: epoch_batches(items, args.batch, rng, tok.pad_id),
        val_batches=fixed_batches(val_items, args.batch, tok.pad_id),
        steps=steps, lr=args.lr, out=args.out, label="[RL]",
        select="final",
        probe=(lambda m: score_probes(m, tok)) if args.probe_every > 0 else None,
        probe_every_epochs=max(1, args.probe_every),
        extra={"stage": "rl", "base": str(args.ckpt),
               "winners": len(winners), "mean_reward_winners": round(mean_win, 3),
               "mean_reward_samples": round(mean_all, 3),
               "prompts": len(prompts), "samples": args.samples})

    print("\nLanjut evaluasi: python scripts/evaluate.py --ckpt checkpoints/fozan_rl.pt")
    print("Atau bandingkan ketiga checkpoint (SFT/DPO/RL) satu per satu.")


if __name__ == "__main__":
    main()
