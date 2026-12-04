"""
scripts/finetune.py — instruction fine-tuning meme (loss hanya di jawaban).

Ini tahap yang menentukan perilaku Fozan. Struktur yang dipakai:

  * satu epoch = SEMUA contoh train kebagian tepat sekali,
  * LR warmup lalu cosine ke ~0, jadwal tetap; TIDAK berhenti di epoch awal
    hanya karena val loss naik (di data sekecil ini val naik karena hafalan,
    bukan karena model memburuk — itulah yang merusak v1),
  * **probe generasi** (8 pertanyaan held-out, greedy) dijalankan berkala;
    default-nya checkpoint dipilih dari skor probe, bukan dari val loss,
  * bobot disimpan dari EMA di titik yang dipilih (lihat fozan/trainer.py),
  * validasi memakai semua contoh val, deterministik, tiap epoch.

Pemakaian:
  python scripts/finetune.py
  python scripts/finetune.py --epochs 60
  python scripts/finetune.py --select final      (EMA di akhir jadwal)
  python scripts/finetune.py --select best       (val terbaik)
  python scripts/finetune.py --probe-every 4     (probe lebih sering)
  python scripts/finetune.py --save-epochs       (checkpoint EMA tiap epoch)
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
    CKPT_DIR, MEME_SPLIT_FILE, MODEL_CKPT, PRETRAIN_CKPT, SPLIT_SEED,
    VAL_FRACTION, VOCAB_FILE, ModelConfig,
)
from fozan.data import (  # noqa: E402
    describe, encode_examples, epoch_batches, fixed_batches,
    load_examples_grouped, load_group_split, sort_by_length,
    split_group_ids, split_grouped_examples,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.probes import PROBES, score_probes  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    cleanup_distributed, configure_threads, is_main_process, load_checkpoint,
    plan_steps, run_training, setup_distributed, shard_batches, wrap_ddp,
)


def main():
    ap = argparse.ArgumentParser(description="Instruction fine-tuning Fozan")
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = otomatis dari ukuran data (lihat --epochs)")
    ap.add_argument("--epochs", type=float, default=60.0,
                    help="jumlah epoch saat --steps 0; naikkan otomatis saat data bertambah")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="peak LR; 1e-3 terukur paling baik di arsitektur ini")
    ap.add_argument("--select", choices=("probe", "final", "best"), default="probe",
                    help="probe = skor jawaban held-out (disarankan); "
                         "final = EMA akhir jadwal; best = val terbaik")
    ap.add_argument("--probe-every", type=int, default=8,
                    help="probe generasi tiap N epoch (0 = mati)")
    ap.add_argument("--save-epochs", action="store_true",
                    help="simpan checkpoint EMA setiap epoch")
    ap.add_argument("--epoch-dir", type=Path, default=CKPT_DIR / "epochs",
                    help="folder checkpoint per epoch (dengan --save-epochs)")
    ap.add_argument("--target-loss", type=float, default=0.0,
                    help="berhenti kalau val <= nilai ini (0 = mati)")
    ap.add_argument("--patience", type=int, default=0,
                    help="berhenti kalau val tidak membaik N epoch (0 = mati)")
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--pretrain", type=Path, default=PRETRAIN_CKPT)
    ap.add_argument("--no-pretrain", action="store_true",
                    help="abaikan checkpoint pretraining")
    ap.add_argument("--threads", type=int, default=0, help="0 = semua core - 1")
    ap.add_argument("--device", default="auto",
                    help="auto (cuda kalau ada), cpu, cuda, atau cuda:1")
    ap.add_argument("--ddp", action="store_true",
                    help="aktifkan DDP; jalankan lewat torchrun --nproc_per_node=2")
    ap.add_argument("--amp", action="store_true",
                    help="autocast fp16 + GradScaler (hanya GPU CUDA)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", type=Path, default=MODEL_CKPT)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device, rank, world_size, distributed = setup_distributed(
        args.device, require=args.ddp)
    main = is_main_process()
    log = print if main else (lambda *a, **k: None)
    if device.type == "cpu":
        n_threads = configure_threads(args.threads or (1 if distributed else 0))
    else:
        n_threads = 0

    # ---- model & tokenizer ----
    use_pre = (not args.no_pretrain) and Path(args.pretrain).exists()
    if use_pre:
        raw_model, tok, pre = load_checkpoint(args.pretrain, device=device)
        cfg = raw_model.cfg
        pre_val = pre.get("final_val", pre.get("best_val", float("nan")))
        log(f"[Finetune] muat pretraining: {args.pretrain} (val {pre_val:.3f})")
    else:
        if not VOCAB_FILE.exists():
            raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
        tok = Tokenizer.load(VOCAB_FILE)
        cfg = ModelConfig(vocab_size=tok.vocab_size)
        raw_model = FozanGPT(cfg).to(device)
        log("[Finetune] tanpa pretraining -> dari bobot acak "
            "(jalankan scripts/pretrain.py untuk warm start)")
    params = raw_model.num_params()
    model = wrap_ddp(raw_model, device)

    # ---- data ----
    pairs, groups = load_examples_grouped()
    if MEME_SPLIT_FILE.exists():
        train_groups, val_groups = load_group_split(MEME_SPLIT_FILE)
        # Grup core-* tidak pernah masuk validasi.
        train_groups |= {g for g in groups if g.startswith("core-")}
        observed = {g for g in groups if g}
        missing = observed - train_groups - val_groups
        if missing:
            raise SystemExit(
                f"{len(missing)} grup SFT tidak ada di manifest split "
                f"({sorted(missing)[:3]}). Jalankan ulang: "
                f"python scripts/build_meme_dataset.py")
        train_pairs = [p for p, g in zip(pairs, groups) if g in train_groups]
        val_pairs = [p for p, g in zip(pairs, groups) if g in val_groups]
        split_note = f"manifest {MEME_SPLIT_FILE.name}"
    else:
        train_pairs, val_pairs = split_grouped_examples(
            pairs, groups, args.val_fraction)
        _, val_groups = split_group_ids(groups, args.val_fraction)
        split_note = "fallback split per-grup"
    items = sort_by_length(encode_examples(train_pairs, tok, cfg.block_size))
    val_items = sort_by_length(encode_examples(val_pairs, tok, cfg.block_size))
    if not items or not val_items:
        raise SystemExit(
            f"Split kosong (train {len(items)}, val {len(val_items)}). Periksa "
            f"manifest {MEME_SPLIT_FILE.name} atau jalankan ulang build dataset.")

    n_groups = len({g for g in groups if g})
    stats = describe(pairs, tok, cfg)
    log(f"[Finetune] {len(pairs)} contoh | train {len(items)} / val {len(val_items)} "
        f"| token/contoh rata-rata {stats['token_rata2']} (max {stats['token_terpanjang']})")
    if n_groups:
        log(f"[Finetune] split per-grup ({split_note}): {n_groups} grup meme, "
            f"{len(val_groups)} grup di validasi")
    log(f"[Finetune] kompresi BPE: {stats['char_rata2']} char -> "
        f"{stats['token_rata2']} token ({stats['kompresi']}x)")
    log(f"[Finetune] konteks {cfg.block_size} | semua contoh muat: "
        f"{'ya' if stats['muat_semua'] else 'TIDAK'}")

    # ---- jadwal mengikuti ukuran data ----
    total_per_epoch = max(world_size, math.ceil(len(items) / max(args.batch, 1)))
    per_epoch = max(1, total_per_epoch // world_size)
    steps, step_note = plan_steps(per_epoch, args.epochs, args.steps)
    val_batches = fixed_batches(val_items, args.batch, tok.pad_id)

    log(f"[Finetune] model {params:,} params | "
        f"{cfg.layers} layer | dim {cfg.dim} | {device} | "
        f"{world_size} proses | {n_threads if n_threads else 'GPU'} thread")
    log(f"[Finetune] {steps} langkah ({step_note}) | validasi "
        f"{len(val_batches)} batch / {len(val_items)} contoh tiap epoch")
    if args.probe_every > 0:
        log(f"[Finetune] probe: {len(PROBES)} pertanyaan held-out (greedy) "
            f"tiap {args.probe_every} epoch -> pilih checkpoint")

    rng = random.Random(SPLIT_SEED)
    probe = (lambda m: score_probes(m, tok)) if args.probe_every > 0 else None

    def make_epoch_batches():
        batches = epoch_batches(items, args.batch, rng, tok.pad_id)
        return shard_batches(batches, rank, world_size)

    run_training(
        model=model, tokenizer=tok,
        make_epoch_batches=make_epoch_batches,
        val_batches=val_batches,
        steps=steps, lr=args.lr, out=args.out, label="[Finetune]",
        patience_epochs=args.patience, target_loss=args.target_loss,
        select=args.select, probe=probe,
        probe_every_epochs=max(1, args.probe_every),
        extra={"stage": "finetune", "examples": len(pairs),
               "val_examples": len(val_items)},
        device=device, amp=args.amp,
        epoch_dir=args.epoch_dir if args.save_epochs else None)

    cleanup_distributed()
    log(f"Checkpoint terpilih: {args.out}")


if __name__ == "__main__":
    main()
