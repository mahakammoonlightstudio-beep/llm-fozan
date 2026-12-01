"""
pretrain.py — Tahap 3: Pretraining Fozan

Melatih model memprediksi token berikutnya menggunakan korpus teks
(seluruh isi dataset, teks mentah). Hasilnya: model paham struktur bahasa,
kata, angka, dan tanda baca — tapi belum tahu cara "menjawab" perintah.

Pipeline lengkap:
  python prepare.py      # Tahap 0: siapkan data
  python pretrain.py     # Tahap 3: pretraining  -> fozan_pretrain.pt
  python finetune.py     # Tahap 4: fine-tuning -> fozan_mini.pt
  python evaluate.py     # Tahap 5: evaluasi
  python chat.py         # Tahap 6: inference
"""
import argparse
import glob
import math
import os
import time

import torch

from model import FozanMini
from tokenizer import Tokenizer
from train import get_batch, estimate_loss


def load_pretrain_corpus(files):
    """Korpus pretraining = teks mentah semua dataset (tanpa label struktur)."""
    parts = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        # buang baris header/notes di awal (sebelum blok pemisah pertama)
        BLOCK = "=" * 60
        if BLOCK in text:
            text = text.split(BLOCK, 1)[1]
        parts.append(text.strip())
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--block", type=int, default=192)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target-loss", type=float, default=0.8,
                    help="berhenti lebih awal kalau val loss sudah di bawah ini "
                         "(0 = matikan early stopping)")
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--threads", type=int, default=0,
                    help="jumlah thread CPU (0 = otomatis)")
    ap.add_argument("--out", default="fozan_pretrain.pt")
    args = ap.parse_args()

    torch.manual_seed(1337)
    torch.set_num_threads(max(1, args.threads or os.cpu_count() - 2))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = "cpu"

    # ---- korpus pretraining ----
    files = sorted(glob.glob("fozan_mini_*_dataset.txt"))
    if not files:
        raise SystemExit("Tidak ada dataset (fozan_mini_*_dataset.txt).")
    corpus = load_pretrain_corpus(files)

    tok = Tokenizer.build([corpus])
    ids = tok.encode(corpus)
    data = torch.tensor(ids, dtype=torch.long).tolist()

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"[Pretrain] korpus: {files}")
    print(f"[Pretrain] vocab {tok.vocab_size} chars | tokens {len(data):,} "
          f"(train {n:,} / val {len(data) - n:,})")

    params = {"batch": args.batch, "block": args.block}
    model = FozanMini(tok.vocab_size, dim=args.dim, heads=args.heads,
                      layers=args.layers, block_size=args.block).to(device)
    print(f"[Pretrain] model {model.num_params():,} params "
          f"| threads {torch.get_num_threads()}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps,
        pct_start=0.15, anneal_strategy="cos")

    t0 = time.time()
    stopped_early = False
    for step in range(1, args.steps + 1):
        x, y = get_batch(train_data, args.batch, args.block, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            vl = estimate_loss(model, val_data, params, device)
            speed = step / (time.time() - t0)
            eta = (args.steps - step) / speed
            print(f"step {step:5d}/{args.steps} | train {loss.item():.4f} "
                  f"| val {vl['loss']:.4f} | {speed:.1f} steps/s "
                  f"| ETA {math.ceil(eta)}s")
            if args.target_loss > 0 and vl["loss"] < args.target_loss:
                print(f">>> val loss < {args.target_loss}: model sudah paham "
                      f"korpustu, berhenti lebih awal (hemat "
                      f"{math.ceil(eta)}s)")
                stopped_early = True
                break

    torch.save({
        "model_state": model.state_dict(),
        "config": {"vocab_size": tok.vocab_size, "dim": args.dim,
                   "heads": args.heads, "layers": args.layers,
                   "block_size": args.block},
        "itos": tok.itos, "stoi": tok.stoi,
        "stopped_early": stopped_early,
    }, args.out)
    print(f"\nPretraining selesai {time.time() - t0:.1f}s -> {args.out}"
          f"{' (early stop!)' if stopped_early else ''}")
    print(f"Lanjut Tahap 4: python finetune.py")


if __name__ == "__main__":
    main()
