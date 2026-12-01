"""
scripts/build_hf_repo.py — siapkan folder upload untuk Hugging Face Models.

Folder hasil (`hf_repo/`) berisi:

    README.md                  model card (dari HF_CARD.md)
    LICENSE
    requirements.txt
    config.json                metadata arsitektur untuk halaman HF
    generation_config.json     default sampling
    tokenizer_config.json      tokenizer + chat template
    special_tokens_map.json
    chat_template.jinja
    vocab.json                 vocab char-level
    model.safetensors          bobot utama dalam format Safetensors
    app.py                     demo Gradio (opsional, untuk HF Spaces)
    fozan/                     paket model + tokenizer + chat engine
    scripts/chat.py            CLI chat
    checkpoints/*.pt           checkpoint training asli
    data/prepared/vocab.json

Pemakaian:
    python scripts/build_hf_repo.py
    python scripts/build_hf_repo.py --out hf_repo --only fozan_mini.pt

Setelah itu:
    hf auth login
    hf upload MrFozan/fozan-mini hf_repo --repo-type model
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

import torch  # noqa: E402
from safetensors.torch import save_model  # noqa: E402

from fozan.config import ASST, END, PAD, USER  # noqa: E402
from fozan.trainer import load_checkpoint  # noqa: E402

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

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "{{ '<USER> ' + message['content'] + '<END><ASST> ' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + '<END>' }}"
    "{% endif %}"
    "{% endfor %}"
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


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"  + {path.name}")


def export_safetensors_and_config(out: Path) -> None:
    """Ekspor bobot utama + metadata agar halaman HF menampilkan
    Safetensors, model size, tensor type, dan chat template."""
    ckpt_path = ROOT / "checkpoints" / "fozan_mini.pt"
    if not ckpt_path.exists():
        print("  ! lewati metadata: checkpoints/fozan_mini.pt belum ada")
        return

    model, tokenizer, ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]

    # save_model menangani weight tying (tok.weight == head.weight) dengan
    # hanya menyimpan satu salinan, jadi parameter count tetap 735.232.
    save_model(model, out / "model.safetensors")
    print("  + model.safetensors")

    special = tokenizer.special_ids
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
        "use_cache": True,
        "bos_token_id": special[USER],
        "eos_token_id": special[END],
        "pad_token_id": special[PAD],
        "sep_token_id": special[END],
    }
    write_json(out / "config.json", config)

    write_json(out / "generation_config.json", {
        "bos_token_id": special[USER],
        "eos_token_id": special[END],
        "pad_token_id": special[PAD],
        "do_sample": True,
        "temperature": 0.3,
        "top_k": 20,
        "top_p": 0.85,
        "repetition_penalty": 1.25,
        "max_new_tokens": 160,
    })

    added = {
        str(idx): {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }
        for token, idx in special.items()
    }
    write_json(out / "tokenizer_config.json", {
        "tokenizer_class": "FozanTokenizer",
        "model_max_length": cfg["block_size"],
        "clean_up_tokenization_spaces": False,
        "chat_template": CHAT_TEMPLATE,
        "pad_token": PAD,
        "eos_token": END,
        "bos_token": USER,
        "unk_token": PAD,
        "additional_special_tokens": [USER, ASST, END],
        "added_tokens_decoder": added,
    })

    write_json(out / "special_tokens_map.json", {
        "bos_token": USER,
        "eos_token": END,
        "pad_token": PAD,
        "unk_token": PAD,
        "additional_special_tokens": [USER, ASST, END],
    })

    (out / "chat_template.jinja").write_text(CHAT_TEMPLATE + "\n",
                                            encoding="utf-8")
    print("  + chat_template.jinja")

    # vocab di root memudahkan orang yang ingin memuat tokenizer custom.
    copy_file(ROOT / "data" / "prepared" / "vocab.json",
              out / "vocab.json", out)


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

    export_safetensors_and_config(out)

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nSelesai: {out}")
    print(f"Ukuran : {total / 1024 / 1024:.2f} MB")
    print("\nUpload:")
    print("  hf auth login")
    print("  hf upload MrFozan/fozan-mini hf_repo --repo-type model")


if __name__ == "__main__":
    main()
