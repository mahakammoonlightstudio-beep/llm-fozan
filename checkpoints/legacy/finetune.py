"""
finetune.py — Tahap 4: Instruction Fine-tuning Fozan

Melatih model pada pasangan USER -> ASSISTANT dari semua dataset
(conversation + mathematics). Loss dihitung HANYA pada jawaban asisten
(loss masking); pertanyaan hanya jadi konteks — persis cara LLM besar
diajari "berperilaku".

Kalau fozan_pretrain.pt ada (Tahap 3), bobot dimulai dari hasil
pretraining. Kalau tidak, dilatih dari nol (tetap bisa, hanya kurang optimal).

Output: fozan_mini.pt (dipakai evaluate.py & chat.py)
"""
import argparse
import glob
import math
import os
import random
import time

import torch

from model import FozanMini
from prepare import parse_dataset
from tokenizer import Tokenizer


def build_examples(files):
    pairs = []
    for src in sorted(files):
        pairs.extend(parse_dataset(src))
    return pairs


def sort_pairs_by_length(pairs, tok):
    """Bucketing: urutkan contoh berdasarkan panjang token.
    Batch diambil dari jendela berurutan -> satu batch isinya contoh
    dengan panjang mirip -> padding minimal -> komputasi efisien."""
    def length(pair):
        user, assistant = pair
        return len(f"<USER> {user} <END> <ASST> {assistant} <END>")
    return sorted(pairs, key=length)


def make_batch(pairs, tok, batch_size, block_size, rng):
    """Batch instruksi dengan loss mask di jawaban asisten.

    Dynamic padding: panjang batch mengikuti contoh TERPANJANG di batch itu
    (bukan block_size penuh) -> tidak ada komputasi terbuang di padding."""
    USER_OPEN, ASST_OPEN, END = "<USER>", "<ASST>", "<END>"
    pad_id = tok.stoi.get("\n", 0)

    n = len(pairs)
    xs, ys, ms = [], [], []
    while len(xs) < batch_size:
        # ambil potongan berurutan (panjang mirip karena sudah diurutkan)
        start = rng.randint(0, max(0, n - batch_size))
        chunk = pairs[start:start + batch_size]
        for user, assistant in chunk:
            if len(xs) >= batch_size:
                break
            q = f"{USER_OPEN} {user} {END} {ASST_OPEN} "
            a = f"{assistant} {END}"
            qi, ai = tok.encode(q), tok.encode(a)
            if len(qi) + len(ai) > block_size:
                continue  # contoh terlalu panjang untuk konteks

            full = qi + ai
            x = full[:-1]                # input
            y = full[1:]                 # target (digeser 1)
            # mask: 1 hanya di token jawaban (y[i] berasal dari full[i+1])
            m = [0] * (len(qi) - 1) + [1] * len(ai)
            xs.append(x); ys.append(y); ms.append(m)

    # dynamic padding ke panjang max di batch ini (bukan block_size)
    T = max(len(x) for x in xs)
    xs = [x + [pad_id] * (T - len(x)) for x in xs]
    ys = [y + [pad_id] * (T - len(y)) for y in ys]
    ms = [m + [0] * (T - len(m)) for m in ms]

    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    m = torch.tensor(ms, dtype=torch.float)
    return x, y, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--block", type=int, default=192)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--target-loss", type=float, default=0.5,
                    help="berhenti lebih awal kalau val loss sudah di bawah ini "
                         "(0 = matikan early stopping)")
    ap.add_argument("--pretrain", default="fozan_pretrain.pt")
    ap.add_argument("--out", default="fozan_mini.pt")
    args = ap.parse_args()

    torch.manual_seed(1337)
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = "cpu"
    rng = random.Random(1337)

    # ---- data ----
    files = sorted(glob.glob("fozan_mini_*_dataset.txt"))
    pairs = build_examples(files)
    if not pairs:
        raise SystemExit("Tidak ada pasangan USER/ASSISTANT ditemukan.")
    print(f"[Finetune] {len(pairs)} contoh instruksi dari {len(files)} dataset")

    # vocab: pakai vocab pretraining kalau ada (sumber teks lebih luas),
    # kalau tidak, bangun dari pasangan + marker instruksi
    if os.path.exists(args.pretrain):
        pre = torch.load(args.pretrain, map_location="cpu", weights_only=False)
        tok = Tokenizer(pre["itos"], pre["stoi"])
        print(f"[Finetune] muat pretraining: {args.pretrain}")
    else:
        pre = None
        tok = Tokenizer.build([p for pair in pairs for p in pair],
                              extra_chars="<USER><ASST><END>")
        print(f"[Finetune] pretraining tidak ditemukan -> dari nol "
              f"(jalankan pretrain.py dulu untuk hasil lebih baik)")

    # split 90/10 untuk evaluasi
    rng2 = random.Random(42)
    shuffled = pairs[:]
    rng2.shuffle(shuffled)
    n_val = max(1, int(0.1 * len(shuffled)))
    val_pairs = sort_pairs_by_length(shuffled[:n_val], tok)
    train_pairs = sort_pairs_by_length(shuffled[n_val:], tok)

    # ---- model ----
    # kalau ada checkpoint pretraining, ikuti KONFIGURASINYA (vocab, dim, konteks)
    # supaya positional embedding & ukuran layer cocok persis
    cfg = {"vocab_size": tok.vocab_size, "dim": args.dim,
           "heads": args.heads, "layers": args.layers,
           "block_size": args.block}
    if pre is not None:
        pre_cfg = pre["config"]
        cfg = {"vocab_size": pre_cfg["vocab_size"], "dim": pre_cfg["dim"],
               "heads": pre_cfg["heads"], "layers": pre_cfg["layers"],
               "block_size": pre_cfg["block_size"]}

    model = FozanMini(cfg["vocab_size"], dim=cfg["dim"], heads=cfg["heads"],
                      layers=cfg["layers"], block_size=cfg["block_size"]).to(device)
    if pre is not None:
        model.load_state_dict(pre["model_state"])
    print(f"[Finetune] model {model.num_params():,} params "
          f"| konteks {cfg['block_size']} | train {len(train_pairs)} / val {len(val_pairs)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps,
        pct_start=0.15, anneal_strategy="cos")

    def eval_val():
        model.eval()
        total, n = 0.0, 0
        with torch.inference_mode():
            for _ in range(6):
                x, y, m = make_batch(val_pairs, tok, args.batch,
                                     cfg["block_size"], rng2)
                _, loss = model(x, y, loss_mask=m)
                total += loss.item(); n += 1
        model.train()
        return total / max(n, 1)

    t0 = time.time()
    stopped_early = False
    for step in range(1, args.steps + 1):
        x, y, m = make_batch(train_pairs, tok, args.batch, cfg["block_size"], rng)
        _, loss = model(x, y, loss_mask=m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == args.steps:
            vl = eval_val()
            speed = step / (time.time() - t0)
            eta = (args.steps - step) / speed
            print(f"step {step:5d}/{args.steps} | train {loss.item():.4f} "
                  f"| val {vl:.4f} | {speed:.1f} steps/s "
                  f"| ETA {math.ceil(eta)}s")
            if args.target_loss > 0 and vl < args.target_loss:
                print(f">>> val loss < {args.target_loss}: Fozan sudah hafal, "
                      f"berhenti lebih awal (hemat {math.ceil(eta)}s)")
                stopped_early = True
                break

    torch.save({
        "model_state": model.state_dict(),
        # simpan config model yang BENAR-BENAR dibangun (bukan argumen CLI),
        # supaya evaluate.py & chat.py bisa membangun model ukuran yang cocok
        "config": {"vocab_size": tok.vocab_size, "dim": cfg["dim"],
                   "heads": cfg["heads"], "layers": cfg["layers"],
                   "block_size": cfg["block_size"]},
        "itos": tok.itos, "stoi": tok.stoi,
        "stopped_early": stopped_early,
    }, args.out)
    print(f"\nFine-tuning selesai {time.time() - t0:.1f}s -> {args.out}"
          f"{' (early stop!)' if stopped_early else ''}")
    print(f"Lanjut Tahap 5: python evaluate.py")


if __name__ == "__main__":
    main()
