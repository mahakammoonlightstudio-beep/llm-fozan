"""
scripts/train.py — jalur cepat: pretrain lalu finetune dalam satu perintah.

Tidak ada implementasi training ketiga di sini (dulu ada train.py yang
melatih dengan logika split & masking berbeda sendiri — sumber kebingungan).
Script ini hanya memanggil dua tahap yang sudah benar, berurutan.

Pemakaian:
  python scripts/train.py
  python scripts/train.py --finetune-epochs 50
  python scripts/train.py --pretrain-steps 400 --finetune-steps 800
  python scripts/train.py --skip-pretrain
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def budget(steps: int, epochs) -> list[str]:
    """Teruskan --steps kalau diminta, atau --epochs; kalau tidak, biarkan auto."""
    if steps and steps > 0:
        return ["--steps", str(steps)]
    if epochs:
        return ["--epochs", str(epochs)]
    return []


def run(script: str, extra: list[str]) -> None:
    cmd = [sys.executable, str(SCRIPTS / script), *extra]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Pretrain + finetune sekaligus")
    ap.add_argument("--prepare", action="store_true",
                    help="jalankan scripts/prepare.py dulu (vocab ulang)")
    ap.add_argument("--skip-pretrain", action="store_true")
    # default None/0 = biarkan tahap itu menghitung langkahnya sendiri dari data
    ap.add_argument("--pretrain-epochs", type=float, default=None)
    ap.add_argument("--finetune-epochs", type=float, default=None)
    ap.add_argument("--pretrain-steps", type=int, default=0)
    ap.add_argument("--finetune-steps", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    threads = ["--threads", str(args.threads)]
    if args.prepare:
        run("prepare.py", [])
    if not args.skip_pretrain:
        run("pretrain.py", [*budget(args.pretrain_steps, args.pretrain_epochs), *threads])
    run("finetune.py", [*budget(args.finetune_steps, args.finetune_epochs), *threads])
    print("\nSelesai. Coba: python scripts/evaluate.py lalu python scripts/chat.py")


if __name__ == "__main__":
    main()
