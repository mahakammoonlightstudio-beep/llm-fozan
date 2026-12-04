"""
scripts/train.py (v3) — versi satu perintah: prepare + pretrain + finetune.

Pemakaian:
  python scripts/train.py
  python scripts/train.py --skip-pretrain
  python scripts/train.py --epochs 40
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPTS / name)] + (extra_args or [])
    print(f"\n===== python scripts/{name} {' '.join(extra_args or [])} =====")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"{name} gagal (kode {result.returncode})")


def main():
    ap = argparse.ArgumentParser(description="Pipeline Fozan sekaligus")
    ap.add_argument("--vocab", type=int, default=0, help="ukuran vocab (0 = default)")
    ap.add_argument("--epochs", type=float, default=0,
                    help="override epoch finetune (0 = default tiap skrip)")
    ap.add_argument("--skip-pretrain", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    run("prepare.py", ["--vocab", str(args.vocab)] if args.vocab else [])

    if not args.skip_pretrain:
        pre = ["--threads", str(args.threads)] if args.threads else []
        run("pretrain.py", pre)

    fin = []
    if args.epochs:
        fin += ["--epochs", str(args.epochs)]
    if args.threads:
        fin += ["--threads", str(args.threads)]
    run("finetune.py", fin)

    print("\nPipeline selesai. Bobot akhir: checkpoints/fozan_mini_meme.pt")


if __name__ == "__main__":
    main()
