"""
scripts/pretrain.py (v3) — Tahap 3: warm start pada format chat + korpus extra.

Pretraining memakai urutan token yang IDENTIK dengan fine-tuning
(fozan.data.chat_stream), jadi checkpoint awal sudah tahu format <USER>/
<ASST>/<END> dan gaya jawaban sebelum SFT dimulai.

Korpus meme mentah dari data/extra/*.txt dicampur ke pretraining supaya model
melihat kosakata dan gaya caption lebih luas sebelum SFT.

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

from fozan.config import (  # noqa: E402
    MODEL_CONTEXT, PRETRAIN_CKPT, VOCAB_FILE, ModelConfig,
)
from fozan.data import (  # noqa: E402
    batch_windows, chat_stream, docs_stream, extra_documents, fixed_windows,
    load_examples, split_examples,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    cleanup_distributed, configure_threads, is_main_process, plan_steps,
    run_training, setup_distributed, shard_batches, wrap_ddp,
)


def main():
    ap = argparse.ArgumentParser(description="Pretraining bahasa Fozan")
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = otomatis dari ukuran korpus (lihat --epochs)")
    ap.add_argument("--epochs", type=float, default=30.0,
                    help="jumlah epoch korpus saat --steps 0")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--block", type=int, default=128,
                    help="panjang window per langkah (bukan batas konteks model)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target-loss", type=float, default=0.0,
                    help="berhenti kalau val <= nilai ini (0 = mati)")
    ap.add_argument("--patience", type=int, default=0,
                    help="berhenti kalau val tidak membaik N epoch (0 = mati)")
    ap.add_argument("--threads", type=int, default=0, help="0 = semua core - 1")
    ap.add_argument("--device", default="auto",
                    help="auto (cuda kalau ada), cpu, cuda, atau cuda:1")
    ap.add_argument("--ddp", action="store_true",
                    help="aktifkan DDP; jalankan lewat torchrun --nproc_per_node=2")
    ap.add_argument("--amp", action="store_true",
                    help="autocast fp16 + GradScaler (hanya GPU CUDA)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", type=Path, default=PRETRAIN_CKPT)
    args = ap.parse_args()

    if not VOCAB_FILE.exists():
        raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
    tok = Tokenizer.load(VOCAB_FILE)
    torch.manual_seed(args.seed)
    device, rank, world_size, distributed = setup_distributed(
        args.device, require=args.ddp)
    main = is_main_process()
    log = print if main else (lambda *a, **k: None)
    if device.type == "cpu":
        n_threads = configure_threads(args.threads or (1 if distributed else 0))
    else:
        n_threads = 0

    # ---- data: format chat yang sama dengan fine-tuning + korpus extra ----
    pairs = load_examples()
    train_pairs, val_pairs = split_examples(pairs)
    train_ids = chat_stream(train_pairs, tok)
    val_ids = chat_stream(val_pairs, tok)

    extras = extra_documents()
    extra_ids = docs_stream(extras, tok)
    # extra dicampur TIGA kali berulang supaya tidak tenggelam oleh percakapan
    train_stream = torch.cat([train_ids, extra_ids, train_ids, extra_ids,
                              train_ids, extra_ids, train_ids])
    val_stream = val_ids if len(val_ids) >= args.block + 2 else train_ids

    cfg = ModelConfig(vocab_size=tok.vocab_size,
                      block_size=max(args.block, MODEL_CONTEXT))
    raw_model = FozanGPT(cfg).to(device)
    params = raw_model.num_params()
    model = wrap_ddp(raw_model, device)

    log(f"[Pretrain] {len(pairs)} pasangan: train {len(train_pairs)} contoh "
        f"({len(train_ids):,} token) | val {len(val_pairs)} contoh "
        f"({len(val_ids):,} token)")
    if extras:
        log(f"[Pretrain] extra: {len(extras)} dokumen ({len(extra_ids):,} token) "
            f"dicampur ke korpus train")
    log(f"[Pretrain] format chat <USER>/<ASST>/<END> | window {args.block} | "
        f"konteks model {cfg.block_size} | vocab {tok.vocab_size}")
    log(f"[Pretrain] model {params:,} params | "
        f"{cfg.layers} layer | dim {cfg.dim} | {device} | "
        f"{world_size} proses | {n_threads if n_threads else 'GPU'} thread")

    total_per_epoch = max(world_size, len(train_stream) // (args.batch * args.block))
    per_epoch = max(1, total_per_epoch // world_size)
    steps, step_note = plan_steps(per_epoch, args.epochs, args.steps)
    total_epochs = math.ceil(steps / per_epoch)
    eval_every = max(1, total_epochs // 8)
    val_batches = fixed_windows(val_stream, args.block, n=8, device=device)
    log(f"[Pretrain] {steps} langkah ({step_note}) | validasi tiap "
        f"{eval_every} epoch ({len(val_batches)} window)")

    def make_epoch_batches():
        batches = [batch_windows(train_stream, args.batch, args.block,
                                 device=device)
                   for _ in range(total_per_epoch)]
        return shard_batches(batches, rank, world_size)

    run_training(
        model=model, tokenizer=tok,
        make_epoch_batches=make_epoch_batches, val_batches=val_batches,
        steps=steps, lr=args.lr, out=args.out, label="[Pretrain]",
        eval_every_epochs=eval_every, patience_epochs=args.patience,
        target_loss=args.target_loss, extra={"stage": "pretrain"},
        device=device, amp=args.amp)

    cleanup_distributed()
    log("Lanjut Tahap 4: python scripts/finetune.py")


if __name__ == "__main__":
    main()
