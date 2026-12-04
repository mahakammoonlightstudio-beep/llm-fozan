"""
scripts/package_kaggle.py — siapkan dataset kode untuk training di Kaggle.

Kaggle hanya dipakai sebagai komputasi (GPU T4 x2). Dataset meme tetap berasal
dari Hugging Face dan dibangun oleh scripts/build_meme_dataset.py. Skrip ini
menyalin kode + data yang sudah dikurasi ke folder kecil yang bisa diunggah
sebagai private Kaggle Dataset; notebook lalu menyalinnya ke /kaggle/working
karena /kaggle/input bersifat read-only.

Pemakaian:
  python scripts/package_kaggle.py --username NAMA_KAGGLE
  kaggle datasets create -p build/kaggle/upload

Kalau dataset sudah pernah dibuat:
  kaggle datasets version -p build/kaggle/upload -m "update"

`build/kaggle/fozan-meme-src/` adalah isi kode; `build/kaggle/upload/` berisi
satu zip + dataset-metadata.json. Zip dipakai karena Kaggle CLI tidak
mengunggah folder bersarang tanpa mengubah tiap folder menjadi zip terpisah.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

INCLUDE_DIRS = ("fozan", "scripts", "tools", "tests")
INCLUDE_FILES = ("README.md", "AGENTS.md", "LICENSE", "requirements.txt")
INCLUDE_DATA = (
    "data/datasets/meme_id.txt",
    "data/extra/meme_corpus.txt",
    "data/raw/corpus-image-meme-indonesia.csv",
)
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")


def main():
    ap = argparse.ArgumentParser(description="Bundel proyek untuk Kaggle Dataset")
    ap.add_argument("--username", required=True,
                    help="username Kaggle (dipakai di id dataset)")
    ap.add_argument("--slug", default="fozan-meme-src")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "build" / "kaggle" / "fozan-meme-src")
    args = ap.parse_args()

    out = args.out.resolve()
    if ROOT not in out.parents:
        raise SystemExit("Folder output harus di dalam root proyek.")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in INCLUDE_DIRS:
        shutil.copytree(ROOT / name, out / name, ignore=IGNORE)
    for name in INCLUDE_FILES:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, out / name)
    for rel in INCLUDE_DATA:
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(
                f"Data belum ada: {rel}. Jalankan build_meme_dataset.py dulu.")
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())

    # Satu zip utuh: Kaggle CLI tidak mempertahankan folder bersarang saat
    # upload biasa, sedangkan --dir-mode zip memecah tiap folder jadi zip.
    upload = out.parent / "upload"
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir(parents=True)
    archive = upload / "fozan-meme-src.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out).as_posix())

    meta = {
        "title": "Fozan Mini Meme Source",
        "id": f"{args.username}/{args.slug}",
        "licenses": [{"name": "MIT"}],
    }
    (upload / "dataset-metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Kaggle] isi kode: {out}")
    print(f"[Kaggle] upload  : {upload} "
          f"({archive.stat().st_size / 1024 / 1024:.1f} MB zip)")
    print(f"[Kaggle] total data: {size / 1024 / 1024:.1f} MB")
    print("\nLangkah berikutnya:")
    print(f"  cd {upload.relative_to(ROOT)}")
    print("  kaggle datasets create -p .")
    print("  # atau, kalau dataset sudah ada:")
    print("  kaggle datasets version -p . -m \"update\"")
    print("  lalu sesuaikan id + dataset_sources di kaggle/kernel-metadata.json")
    print("  dan jalankan: kaggle kernels push -p kaggle "
          "--accelerator NvidiaTeslaT4")


if __name__ == "__main__":
    main()
