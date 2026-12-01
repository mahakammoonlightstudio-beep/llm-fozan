"""
train.py — Latih FozanMini di CPU (i3-1215U, 8GB RAM).

Pemakaian:
  python prepare.py                  # sekali, siapkan data
  python train.py                    # training default (~3-5 menit)
  python train.py --steps 6000       # training lebih lama
"""
import argparse
import json
import math
import os
import time

import torch

from model import FozanMini


def encode(s, stoi):
    return [stoi[c] for c in s if c in stoi]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.tensor(data[i:i + block_size]) for i in ix])
    y = torch.stack([torch.tensor(data[i + 1:i + block_size + 1]) for i in ix])
    return x.to(device), y.to(device)


def estimate_loss(model, data, params, device, iters=6):
    model.eval()
    out = {}
    with torch.inference_mode():
        for _ in range(iters):
            x, y = get_batch(data, params["batch"], params["block"], device)
            _, loss = model(x, y)
            out["loss"] = out.get("loss", 0.0) + loss.item() / iters
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--block", type=int, default=192)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0,
                    help="jumlah thread CPU (0 = otomatis)")
    ap.add_argument("--out", default="fozan_mini.pt")
    args = ap.parse_args()

    torch.manual_seed(1337)
    device = "cpu"
    torch.set_num_threads(max(1, args.threads or os.cpu_count() - 2))
    try:
        torch.set_num_interop_threads(1)  # hindari oversubscription
    except RuntimeError:
        pass  # sudah pernah diset di proses ini

    # ---- data ----
    with open("data/vocab.json", encoding="utf-8") as f:
        v = json.load(f)
    itos, stoi = v["itos"], v["stoi"]
    with open("data/corpus.txt", encoding="utf-8") as f:
        corpus = f.read()

    ids = encode(corpus, stoi)
    data = torch.tensor(ids, dtype=torch.long).tolist()

    # split 90/10
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"Vocab: {len(itos)} chars | tokens: {len(data):,} "
          f"(train {n:,} / val {len(data) - n:,})")

    params = {"batch": args.batch, "block": args.block}

    # ---- model ----
    model = FozanMini(len(itos), dim=args.dim, heads=args.heads,
                      layers=args.layers, block_size=args.block,
                      dropout=args.dropout).to(device)
    print(f"Model: {model.num_params():,} parameters | device: {device} "
          f"| threads: {torch.get_num_threads()}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps,
        pct_start=0.15, anneal_strategy="cos")

    ckpt = {
        "model_state": model.state_dict(),
        "config": {"vocab_size": len(itos), "dim": args.dim,
                   "heads": args.heads, "layers": args.layers,
                   "block_size": args.block},
        "itos": itos,
        "stoi": stoi,
    }

    # ---- training ----
    t0 = time.time()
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
            vl_val = vl["loss"] if len(val_data) > args.block + 1 else float("nan")
            speed = step / (time.time() - t0)
            eta = (args.steps - step) / speed
            print(f"step {step:5d}/{args.steps} | train loss {loss.item():.4f} "
                  f"| val loss {vl_val:.4f} | {speed:.1f} steps/s "
                  f"| ETA {math.ceil(eta)}s")

    # ---- simpan ----
    ckpt["model_state"] = model.state_dict()
    torch.save(ckpt, args.out)
    print(f"\nSelesai dalam {time.time() - t0:.1f}s -> {args.out}")
    print(f"Checkpoint: {os.path.getsize(args.out) / 1e6:.1f} MB")
    print("Coba: python chat.py")


if __name__ == "__main__":
    main()
