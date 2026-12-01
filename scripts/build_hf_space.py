"""
scripts/build_hf_space.py — siapkan folder upload untuk Hugging Face Space.

Menghasilkan `hf_space/` berisi demo Gradio minimal:

    README.md                  Space card + metadata SDK
    app.py                     UI chat
    requirements.txt           torch + gradio
    LICENSE
    fozan/                     paket model + tokenizer + chat engine
    data/prepared/vocab.json
    checkpoints/fozan_mini.pt

Pemakaian:
    python scripts/build_hf_space.py
    hf repo create MrFozan/fozan-mini-demo-gradio --type space --sdk gradio
    hf upload MrFozan/fozan-mini-demo-gradio hf_space --repo-type space

Catatan: hosting Space Gradio di cpu-basic gratis membutuhkan PRO.
Demo utama proyek ini memakai Space statis (scripts/build_hf_static_space.py).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "hf_space"

SPACE_CARD = """---
title: Fozan Mini
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
short_description: Mini-LLM 735K parameter bahasa Indonesia
---

# 🤖 Fozan Mini — Demo

Demo interaktif **Fozan Mini**, mini-LLM 735.232 parameter yang dilatih
dari nol di CPU dengan dataset percakapan bahasa Indonesia.

- **Model:** https://huggingface.co/MrFozan/fozan-mini
- **Dataset:** https://huggingface.co/datasets/MrFozan/fozan-mini-dataset
- **Kode:** https://github.com/mahakammoonlightstudio-beep/llm-fozan

## Batasan

Model ini hanya dilatih dari 225 contoh percakapan pendek. Pertanyaan di
luar pola dataset kemungkinan besar dijawab ngawur. Jangan gunakan output
untuk fakta penting, hitungan besar, atau nasihat apa pun.

## Dukung

- 🇮🇩 Saweria — https://saweria.co/MahakamMoonStudio
- 🌍 PayPal — https://www.paypal.com/paypalme/mrfozan
- 🎁 Sociabuzz — https://sociabuzz.com/mahakam_moonlight_studio/tribe
"""

REQUIREMENTS = """torch>=2.1
gradio==5.50.0
"""

FILES = (
    ("app.py", "app.py"),
    ("LICENSE", "LICENSE"),
    ("checkpoints/fozan_mini.pt", "checkpoints/fozan_mini.pt"),
    ("data/prepared/vocab.json", "data/prepared/vocab.json"),
)


def copy_file(src: Path, dst: Path, base: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"file tidak ditemukan: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  + {dst.relative_to(base)}")


def copy_package(dst: Path) -> None:
    src_dir = ROOT / "fozan"
    out_dir = dst / "fozan"
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.glob("*.py")):
        shutil.copy2(src, out_dir / src.name)
        print(f"  + fozan/{src.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan folder Hugging Face Space")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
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

    (out / "README.md").write_text(SPACE_CARD, encoding="utf-8")
    print("  + README.md")
    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    print("  + requirements.txt")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nSelesai: {out}")
    print(f"Ukuran : {total / 1024 / 1024:.2f} MB")
    print("\nUpload:")
    print("  hf repo create MrFozan/fozan-mini-demo-gradio --type space --sdk gradio")
    print("  hf upload MrFozan/fozan-mini-demo-gradio hf_space --repo-type space")


if __name__ == "__main__":
    main()
