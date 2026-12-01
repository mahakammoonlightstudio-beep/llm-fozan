"""
scripts/build_hf_static_space.py — siapkan Space statis (tanpa server).

Demo berjalan sepenuhnya di browser: model.safetensors (2,9 MB) diunduh
sekali, lalu forward pass FozanGPT + sampling dilakukan oleh JavaScript.
Space statis gratis, jadi tidak perlu langganan Hugging Face PRO.

Hasil `hf_space_static/`:

    README.md             Space card (sdk: static)
    index.html            halaman demo
    style.css             tampilan
    app.js                UI chat + streaming token
    model.js              implementasi FozanGPT di JavaScript
    model.safetensors     bobot F32 (34 tensor, 735.232 parameter)
    config.json           metadata arsitektur
    vocab.json            tokenizer char-level

Pemakaian:
    python scripts/build_hf_static_space.py
    hf upload MrFozan/fozan-mini-demo hf_space_static --repo-type space
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safetensors.torch import save_model  # noqa: E402
from fozan.trainer import load_checkpoint  # noqa: E402

DEFAULT_OUT = ROOT / "hf_space_static"
SOURCE_DIR = ROOT / "space_static"

SOURCE_FILES = (
    "README.md",
    "index.html",
    "style.css",
    "app.js",
    "model.js",
    "favicon.svg",
)


def copy_file(src: Path, dst: Path, base: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"file tidak ditemukan: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  + {dst.relative_to(base)}")


def export_model(out: Path) -> None:
    """Ekspor bobot utama + config.json yang dibaca model.js."""
    ckpt_path = ROOT / "checkpoints" / "fozan_mini.pt"
    if not ckpt_path.exists():
        raise SystemExit(
            f"checkpoint tidak ditemukan: {ckpt_path}\n"
            "Latih dulu: python scripts/prepare.py && python scripts/finetune.py"
        )

    model, _tokenizer, ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]
    save_model(model, out / "model.safetensors")
    print("  + model.safetensors")

    config = {
        "architectures": ["FozanGPT"],
        "model_type": "fozan",
        "vocab_size": cfg["vocab_size"],
        "hidden_size": cfg["dim"],
        "intermediate_size": cfg["hidden_dim"],
        "num_hidden_layers": cfg["layers"],
        "num_attention_heads": cfg["heads"],
        "num_key_value_heads": cfg["kv_heads"],
        "head_dim": cfg["head_dim"],
        "max_position_embeddings": cfg["block_size"],
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": cfg["rope_base"],
        "torch_dtype": "float32",
        "tie_word_embeddings": True,
    }
    (out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("  + config.json")

    copy_file(ROOT / "data" / "prepared" / "vocab.json", out / "vocab.json", out)

    params = sum(p.numel() for p in model.parameters())
    print(f"  parameter: {params:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Siapkan Space statis Hugging Face")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="folder tujuan (default: hf_space_static/)")
    ap.add_argument("--keep", action="store_true",
                    help="jangan hapus folder tujuan yang sudah ada")
    args = ap.parse_args()

    out = args.out.resolve()
    if out.exists() and not args.keep:
        print(f"Menghapus folder lama: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Menyiapkan {out}")
    for name in SOURCE_FILES:
        copy_file(SOURCE_DIR / name, out / name, out)
    export_model(out)

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nSelesai: {out}")
    print(f"Ukuran : {total / 1024 / 1024:.2f} MB")
    print("\nUpload:")
    print("  hf upload MrFozan/fozan-mini-demo hf_space_static --repo-type space")


if __name__ == "__main__":
    main()
