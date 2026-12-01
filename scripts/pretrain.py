"""
scripts/pretrain.py — Tahap 3: warm start pada data yang sama dengan
fine-tuning, dalam FORMAT CHAT.

Dulu tahap ini membaca teks mentah ("USER: ... ASSISTANT: ..."), lalu
fine-tuning memakai token <USER>/<ASST>/<END> yang embedding-nya masih acak.
Model harus belajar format baru di tengah LR tinggi — satu sebab jawaban
ngawur. Sekarang pretraining memakai urutan token yang identik dengan
fine-tuning (`fozan.data.chat_stream`), jadi checkpoint awal sudah tahu
format dan gaya jawabannya.

Korpusnya tetap kecil (~15 ribu token), jadi ini bukan "belajar bahasa umum":
fungsinya warm start untuk Tahap 4.

Pemakaian:
  python scripts/pretrain.py
  python scripts/pretrain.py --steps 600 --block 192 --threads 4
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.config import MODEL_CONTEXT, PRETRAIN_CKPT, VOCAB_FILE, ModelConfig  # noqa: E402
from fozan.data import (  # noqa: E402
    batch_windows, chat_stream, fixed_windows, load_examples, split_examples,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import configure_threads, plan_steps, run_training  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Pretraining bahasa Fozan")
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = otomatis dari ukuran korpus (lihat --epochs)")
    ap.add_argument("--epochs", type=float, default=40.0,
                    help="jumlah epoch korpus saat --steps 0")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--block", type=int, default=192,
                    help="panjang window per langkah (bukan batas konteks model)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target-loss", type=float, default=0.0,
                    help="berhenti kalau val <= nilai ini (0 = mati)")
    ap.add_argument("--patience", type=int, default=0,
                    help="berhenti kalau val tidak membaik N epoch (0 = mati; disarankan 0)")
    ap.add_argument("--threads", type=int, default=0, help="0 = semua core - 1")
    ap.add_argument("--out", type=Path, default=PRETRAIN_CKPT)
    args = ap.parse_args()

    if not VOCAB_FILE.exists():
        raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
    tok = Tokenizer.load(VOCAB_FILE)
    torch.manual_seed(1337)
    n_threads = configure_threads(args.threads)

    # ---- data: format chat yang sama dengan fine-tuning ----
    pairs = load_examples()
    train_pairs, val_pairs = split_examples(pairs)
    train_ids = chat_stream(train_pairs, tok)
    val_ids = chat_stream(val_pairs, tok)

    # konteks model selalu >= 384 (kebutuhan data finetune), window boleh kecil
    cfg = ModelConfig(vocab_size=tok.vocab_size,
                      block_size=max(args.block, MODEL_CONTEXT))
    model = FozanGPT(cfg)

    print(f"[Pretrain] {len(pairs)} pasangan: train {len(train_pairs)} contoh "
          f"({len(train_ids):,} token) | val {len(val_pairs)} contoh "
          f"({len(val_ids):,} token)")
    print(f"[Pretrain] format chat <USER>/<ASST>/<END> | window {args.block} | "
          f"konteks model {cfg.block_size} | vocab {tok.vocab_size}")
    print(f"[Pretrain] model {model.num_params():,} params | "
          f"{cfg.layers} layer | dim {cfg.dim} | {n_threads} thread")

    per_epoch = max(1, len(train_ids) // (args.batch * args.block))
    steps, step_note = plan_steps(per_epoch, args.epochs, args.steps)
    total_epochs = math.ceil(steps / per_epoch)
    eval_every = max(1, total_epochs // 8)
    val_batches = fixed_windows(val_ids, args.block, n=8)
    print(f"[Pretrain] {steps} langkah ({step_note}) | validasi tiap "
          f"{eval_every} epoch ({len(val_batches)} window)")

    def make_epoch_batches():
        return [batch_windows(train_ids, args.batch, args.block)
                for _ in range(per_epoch)]

    run_training(
        model=model, tokenizer=tok,
        make_epoch_batches=make_epoch_batches, val_batches=val_batches,
        steps=steps, lr=args.lr, out=args.out, label="[Pretrain]",
        eval_every_epochs=eval_every, patience_epochs=args.patience,
        target_loss=args.target_loss, extra={"stage": "pretrain"})

    print("Lanjut Tahap 4: python scripts/finetune.py")


if __name__ == "__main__":
    main()
