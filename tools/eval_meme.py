"""
tools/eval_meme.py — evaluasi checkpoint pada tugas meme held-out.

Sumber tugas: data/prepared/meme_eval.jsonl (dibuat scripts/build_meme_dataset.py
dari grup yang masuk validasi). Tidak ada prompt di sini yang dipakai SFT.

Metrik:
  * exact  — jawaban sama persis setelah normalisasi huruf/tanda baca,
  * F1     — token F1 (precision/recall kata), lebih toleran terhadap variasi,
  * contain— reference muncul di jawaban (berguna untuk tugas "teks meme").

Pemakaian:
  python tools/eval_meme.py
  python tools/eval_meme.py --checkpoint checkpoints/fozan_mini_meme.pt --show 2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.chat import generate_answer  # noqa: E402
from fozan.config import MEME_EVAL_FILE, MODEL_CKPT  # noqa: E402
from fozan.trainer import load_checkpoint  # noqa: E402

WORD_RE = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def normalize(text: str) -> str:
    return " ".join(words(text))


def token_f1(pred: str, ref: str) -> float:
    p, r = Counter(words(pred)), Counter(words(ref))
    overlap = sum((p & r).values())
    if not p or not r or not overlap:
        return 0.0
    precision = overlap / sum(p.values())
    recall = overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def main():
    ap = argparse.ArgumentParser(description="Evaluasi held-out Fozan Mini Meme")
    ap.add_argument("--checkpoint", type=Path, default=MODEL_CKPT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0,
                    help="batasi jumlah tugas (0 = semua)")
    ap.add_argument("--show", type=int, default=0,
                    help="tampilkan N contoh per jenis tugas")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    args = ap.parse_args()

    if not MEME_EVAL_FILE.exists():
        raise SystemExit(
            f"Tugas evaluasi tidak ada: {MEME_EVAL_FILE}\n"
            "Jalankan: python scripts/build_meme_dataset.py --no-download")

    tasks = [json.loads(line) for line in
             MEME_EVAL_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        tasks = tasks[:args.limit]
    model, tok, meta = load_checkpoint(args.checkpoint, device=args.device)
    print(f"[Eval] checkpoint: {args.checkpoint}")
    val = meta.get('selected_val', meta.get('final_val',
                                           meta.get('val', float('nan'))))
    print(f"[Eval] {len(tasks)} tugas held-out | device {args.device} | "
          f"val {val:.4f}")

    stats = defaultdict(lambda: {"n": 0, "exact": 0, "f1": 0.0, "contain": 0})
    shown = defaultdict(int)
    for i, task in enumerate(tasks, 1):
        pred = generate_answer(
            model, tok, task["prompt"], temperature=0.01, top_k=1,
            top_p=1.0, repetition_penalty=1.25,
            max_new_tokens=args.max_new_tokens)
        ref = task["reference"]
        kind = task["kind"]
        s = stats[kind]
        s["n"] += 1
        s["exact"] += int(normalize(pred) == normalize(ref))
        s["f1"] += token_f1(pred, ref)
        s["contain"] += int(normalize(ref) in normalize(pred))
        if shown[kind] < args.show:
            shown[kind] += 1
            print(f"\n  [{kind}] {task['prompt'][:120]}")
            print(f"    ref  : {ref[:140]}")
            print(f"    model: {pred[:140]}")
        if i % 25 == 0:
            print(f"  ... {i}/{len(tasks)}")

    print("\n" + "=" * 64)
    total = {"n": 0, "exact": 0, "f1": 0.0, "contain": 0}
    for kind in sorted(stats):
        s = stats[kind]
        for key in total:
            total[key] += s[key]
        print(f"{kind:9s} n={s['n']:3d} | exact {s['exact']/s['n']*100:5.1f}% | "
              f"F1 {s['f1']/s['n']*100:5.1f}% | contain {s['contain']/s['n']*100:5.1f}%")
    print(f"{'TOTAL':9s} n={total['n']:3d} | exact {total['exact']/total['n']*100:5.1f}% | "
          f"F1 {total['f1']/total['n']*100:5.1f}% | "
          f"contain {total['contain']/total['n']*100:5.1f}%")


if __name__ == "__main__":
    main()
