"""
scripts/chat.py — obrolan interaktif dengan Fozan-mini-meme v1.0.

Checkpoint dimuat lengkap (arsitektur + vocab BPE), jadi tidak perlu
menyiapkan vocab.json saat chat. Semua jawaban berhenti di <END>/newline.

Pemakaian:
  python scripts/chat.py
  python scripts/chat.py --checkpoint checkpoints/fozan_mini_meme.pt
  python scripts/chat.py --question "Bikin caption meme tentang kerja lembur."
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

from fozan.chat import ChatEngine  # noqa: E402
from fozan.config import MODEL_CKPT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Chat dengan Fozan-mini-meme")
    ap.add_argument("--checkpoint", type=Path, default=MODEL_CKPT)
    ap.add_argument("--device", default="cpu",
                    help="cpu atau cuda (default cpu; model 1 juta cukup di CPU)")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.85)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--repetition-penalty", type=float, default=1.25)
    ap.add_argument("--question", default="",
                    help="jawab satu pertanyaan lalu keluar (tanpa REPL)")
    args = ap.parse_args()

    if not Path(args.checkpoint).exists():
        raise SystemExit(
            f"Checkpoint tidak ditemukan: {args.checkpoint}\n"
            "Latih dulu di Kaggle/GPU, lalu unduh checkpoints/fozan_mini_meme.pt.")

    engine = ChatEngine(args.checkpoint, device=args.device)
    print(f"Fozan Mini Meme v1.0 | {engine.describe()}")
    print("Perintah: /exit untuk keluar, /reset untuk mulai topik baru.\n")

    def answer(text: str) -> str:
        return engine.answer(
            text, temperature=args.temperature, top_k=args.top_k,
            top_p=args.top_p, max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty)

    if args.question:
        print(f"Kamu : {args.question}")
        print(f"Fozan: {answer(args.question)}")
        return

    while True:
        try:
            text = input("Kamu : ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        if text.lower() == "/reset":
            print("(topik direset; riwayat tidak disimpan)\n")
            continue
        try:
            reply = answer(text)
        except Exception as exc:  # noqa: BLE001
            print(f"  (gagal menghasilkan jawaban: {exc})")
            continue
        print(f"Fozan: {reply}\n")


if __name__ == "__main__":
    main()
