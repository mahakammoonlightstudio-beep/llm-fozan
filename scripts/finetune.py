"""
scripts/finetune.py — Tahap 4: instruction fine-tuning (loss hanya di jawaban).

Ini tahap yang menentukan perilaku Fozan. Struktur yang dipakai sekarang:

  * satu epoch = SEMUA 164 contoh train kebagian tepat sekali (dulu window
    acak dari daftar terurut panjang, jadi ada contoh yang tidak pernah
    terlihat dalam satu epoch),
  * LR warmup lalu cosine ke ~0, jadwal tetap 40 epoch; TIDAK berhenti di
    epoch 3 hanya karena val loss naik (di data sekecil ini val naik karena
    hafalan, bukan karena model memburuk — itulah yang membuat model v2
    tersimpan setelah 63 dari 630 langkah dan jawabannya ngawur),
  * **probe generasi** (8 pertanyaan held-out, greedy) dijalankan tiap
    --probe-every epoch; default-nya checkpoint dipilih dari skor probe,
    bukan dari val loss, supaya pemilihan tidak buta,
  * bobot disimpan dari EMA di titik yang dipilih (lihat fozan/trainer.py),
  * validasi memakai semua 22 contoh val, deterministik, tiap epoch.

Pemakaian:
  python scripts/finetune.py
  python scripts/finetune.py --epochs 60
  python scripts/finetune.py --select final      (EMA di akhir jadwal)
  python scripts/finetune.py --select best       (val terbaik)
  python scripts/finetune.py --probe-every 4     (probe lebih sering)
  python scripts/finetune.py --no-pretrain       (mulai dari bobot acak)
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.config import (  # noqa: E402
    MODEL_CKPT, PRETRAIN_CKPT, SPLIT_SEED, VAL_FRACTION, VOCAB_FILE, ModelConfig,
)
from fozan.data import (  # noqa: E402
    describe, encode_examples, epoch_batches, fixed_batches, load_examples,
    sort_by_length, split_examples,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.probes import PROBES, score_probes  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    configure_threads, load_checkpoint, plan_steps, run_training,
)


def main():
    ap = argparse.ArgumentParser(description="Instruction fine-tuning Fozan")
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = otomatis dari ukuran data (lihat --epochs)")
    ap.add_argument("--epochs", type=float, default=40.0,
                    help="jumlah epoch saat --steps 0; naikkan otomatis saat data bertambah")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="peak LR; 1e-3 direkomendasikan: diuji di mesin ini, "
                         "2e-4 membuat train loss mentok 0.42 (setengah hafal) "
                         "dan hafalan evaluasi 5-7/21; 1e-3 mencapai 0.02 & 20/21")
    ap.add_argument("--select", choices=("probe", "final", "best"), default="probe",
                    help="probe = skor jawaban held-out (disarankan); final = EMA akhir jadwal; best = val terbaik")
    ap.add_argument("--probe-every", type=int, default=8,
                    help="probe generasi tiap N epoch (0 = mati)")
    ap.add_argument("--target-loss", type=float, default=0.0,
                    help="berhenti kalau val <= nilai ini (0 = mati)")
    ap.add_argument("--patience", type=int, default=0,
                    help="berhenti kalau val tidak membaik N epoch (0 = mati; disarankan 0)")
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--pretrain", type=Path, default=PRETRAIN_CKPT)
    ap.add_argument("--no-pretrain", action="store_true",
                    help="abaikan checkpoint pretraining")
    ap.add_argument("--threads", type=int, default=0, help="0 = semua core - 1")
    ap.add_argument("--out", type=Path, default=MODEL_CKPT)
    args = ap.parse_args()

    torch.manual_seed(1337)
    n_threads = configure_threads(args.threads)

    # ---- model & tokenizer ----
    use_pre = (not args.no_pretrain) and Path(args.pretrain).exists()
    if use_pre:
        model, tok, pre = load_checkpoint(args.pretrain)
        cfg = model.cfg
        pre_val = pre.get("final_val", pre.get("best_val", float("nan")))
        print(f"[Finetune] muat pretraining: {args.pretrain} "
              f"(val {pre_val:.3f})")
    else:
        if not VOCAB_FILE.exists():
            raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
        tok = Tokenizer.load(VOCAB_FILE)
        cfg = ModelConfig(vocab_size=tok.vocab_size)
        model = FozanGPT(cfg)
        print("[Finetune] tanpa pretraining -> dari bobot acak "
              "(jalankan scripts/pretrain.py untuk warm start)")

    # ---- data ----
    pairs = load_examples()
    train_pairs, val_pairs = split_examples(pairs, args.val_fraction)
    items = sort_by_length(encode_examples(train_pairs, tok, cfg.block_size))
    val_items = sort_by_length(encode_examples(val_pairs, tok, cfg.block_size))

    stats = describe(pairs, tok, cfg)
    print(f"[Finetune] {len(pairs)} contoh | train {len(items)} / val {len(val_items)} "
          f"| token/contoh rata-rata {stats['token_rata2']} (max {stats['token_terpanjang']})")
    print(f"[Finetune] konteks {cfg.block_size} | semua contoh muat: "
          f"{'ya' if stats['muat_semua'] else 'TIDAK'}")

    # ---- jadwal mengikuti ukuran data ----
    per_epoch = max(1, math.ceil(len(items) / max(args.batch, 1)))
    steps, step_note = plan_steps(per_epoch, args.epochs, args.steps)
    val_batches = fixed_batches(val_items, args.batch, tok.pad_id)

    print(f"[Finetune] model {model.num_params():,} params | "
          f"{cfg.layers} layer | {n_threads} thread")
    print(f"[Finetune] {steps} langkah ({step_note}) | validasi "
          f"{len(val_batches)} batch / {len(val_items)} contoh tiap epoch")
    if args.probe_every > 0:
        print(f"[Finetune] probe: {len(PROBES)} pertanyaan held-out (greedy) "
              f"tiap {args.probe_every} epoch -> pilih checkpoint")

    rng = random.Random(SPLIT_SEED)
    probe = (lambda m: score_probes(m, tok)) if args.probe_every > 0 else None

    run_training(
        model=model, tokenizer=tok,
        make_epoch_batches=lambda: epoch_batches(items, args.batch, rng, tok.pad_id),
        val_batches=val_batches,
        steps=steps, lr=args.lr, out=args.out, label="[Finetune]",
        patience_epochs=args.patience, target_loss=args.target_loss,
        select=args.select, probe=probe,
        probe_every_epochs=max(1, args.probe_every),
        extra={"stage": "finetune", "examples": len(pairs),
               "val_examples": len(val_items)})

    print("Lanjut Tahap 5: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
