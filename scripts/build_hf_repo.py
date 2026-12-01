"""
scripts/build_hf_repo.py — siapkan folder upload untuk Hugging Face Models.

Folder hasil (`hf_repo/`) berisi hanya yang dibutuhkan untuk inference:

    README.md                  model card (dari HF_CARD.md)
    LICENSE
    requirements.txt
    app.py                     demo Gradio (opsional, untuk HF Spaces)
    fozan/                     paket model + tokenizer + chat engine
    scripts/chat.py            CLI chat
    checkpoints/*.pt           bobot model
    data/prepared/vocab.json   vocab char-level

Pemakaian:
    python scripts/build_hf_repo.py
    python scripts/build_hf_repo.py --out hf_repo --only fozan_mini.pt

Setelah itu:
    hf auth login
    hf upload <username>/fozan-mini hf_repo --repo-type model
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "hf_repo"

CHECKPOINTS = (
    "fozan_mini.pt",
    "fozan_dpo.pt",
    "fozan_rl.pt",
    "fozan_pretrain.pt",
)

FILES = (
    ("HF_CARD.md", "README.md"),
    ("LICENSE", "LICENSE"),
    ("requirements.txt", "requirements.txt"),
    ("app.py", "app.py"),
    ("scripts/chat.py", "scripts/chat.py"),
    ("data/prepared/vocab.json", "data/prepared/vocab.json"),
)


def copy_file(src: Path, dst: Path, base: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"file tidak ditemukan: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    try:
        shown = dst.relative_to(base)
    except ValueError:
        shown = dst
    print(f"  + {shown}")


def copy_package(dst: Path) -> None:
    """Salin fozan/*.py tanpa __pycache__."""
    src_dir = ROOT / "fozan"
    out_dir = dst / "fozan"
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.glob("*.py")):
        shutil.copy2(src, out_dir / src.name)
        print(f"  + fozan/{src.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan folder upload Hugging Face")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="folder tujuan (default: hf_repo/)")
    ap.add_argument("--only", nargs="*", choices=CHECKPOINTS,
                    help="checkpoint tertentu saja (default: semua)")
    ap.add_argument("--keep", action="store_true",
                    help="jangan hapus folder tujuan yang sudah ada")
    args = ap.parse_args()

    out = args.out.resolve()
    if out.exists() and not args.keep:
        print(f"Menghapus folder lama: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Menyiapkan {out}")
    for src_name, dst_name in FILES:
        copy_file(ROOT / src_name, out / dst_name, out)
    copy_package(out)

    selected = args.only or CHECKPOINTS
    for name in selected:
        src = ROOT / "checkpoints" / name
        if not src.exists():
            print(f"  ! lewati (belum ada): checkpoints/{name}")
            continue
        copy_file(src, out / "checkpoints" / name, out)

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nSelesai: {out}")
    print(f"Ukuran : {total / 1024 / 1024:.2f} MB")
    print("\nUpload:")
    print("  hf auth login")
    print("  hf upload <username>/fozan-mini hf_repo --repo-type model")


if __name__ == "__main__":
    main()
