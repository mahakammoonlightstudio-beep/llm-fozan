"""
chat.py — Tahap 6: Inference Engine

Fozan menerima prompt dan menghasilkan jawaban secara mandiri:
prompt dibangun sebagai "<USER> pertanyaan <END> <ASST>", lalu model
menyambung jawabannya token demi token (sampling: temperature + top-k).

Pemakaian:
  python chat.py                  # chat interaktif
  python chat.py "Halo"           # satu pertanyaan, lalu keluar
  python chat.py --temp 0.7 --reply 250
"""
import argparse
import warnings

import torch

from model import FozanMini
from tokenizer import Tokenizer

warnings.filterwarnings("ignore", message=".*torch.ao.quantization.*")

def load_model(path="fozan_mini.pt", use_int8=True):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        raise SystemExit(
            f"Checkpoint '{path}' tidak ditemukan.\n"
            f"Latih model dulu, lalu coba lagi:\n"
            f"  python pretrain.py    # Tahap 3\n"
            f"  python finetune.py    # Tahap 4\n"
            f"  (atau versi cepat: python train.py)")
    cfg = ckpt["config"]
    model = FozanMini(cfg["vocab_size"], dim=cfg["dim"], heads=cfg["heads"],
                      layers=cfg["layers"], block_size=cfg["block_size"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    if use_int8:
        # quantization dinamis INT8 untuk layer Linear:
        # generate ~2x lebih cepat di CPU, kualitas praktis setara
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8)
    return model, ckpt["itos"], ckpt["stoi"]


def build_prompt(user_text, stoi):
    """Prompt: <USER> pertanyaan <END> <ASST>"""
    prompt = "<USER> " + user_text + " <END> <ASST> "
    return [stoi[c] for c in prompt if c in stoi]


def generate_reply(model, tok, prompt_ids, max_tokens=200,
                   temperature=0.7, top_k=20):
    block = model.block_size
    idx = torch.tensor([prompt_ids[-block:]], dtype=torch.long)
    # stop di newline (akhir jawaban)
    out = model.generate(idx, max_new_tokens=max_tokens,
                         temperature=temperature, top_k=top_k,
                         stop_char=tok.stoi.get("\n"))
    text = tok.decode(out[0].tolist())
    prompt_text = tok.decode(prompt_ids[-block:])
    if text.startswith(prompt_text):
        reply = text[len(prompt_text):]
    else:
        # fallback: ambil setelah marker <ASST>
        reply = text.split("<ASST>")[-1]
    # potong di akhir jawaban
    for marker in ("<END>", "\n"):
        if marker in reply:
            reply = reply.split(marker)[0]
    return reply.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*", help="pertanyaan sekali-jalan (opsional)")
    ap.add_argument("--ckpt", default="fozan_mini.pt")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--reply", type=int, default=200, help="maks char per jawaban")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--no-int8", action="store_true",
                    help="matikan quantization INT8 (kualitas penuh fp32)")
    args = ap.parse_args()

    model, itos, stoi = load_model(args.ckpt, use_int8=not args.no_int8)
    tok = Tokenizer(itos, stoi)
    print(f"Fozan Mini dimuat ({model.num_params():,} params). "
          f"Ketik 'keluar' untuk berhenti.\n")

    one_shot = " ".join(args.question).strip()

    if one_shot:
        reply = generate_reply(model, tok,
                               build_prompt(one_shot, tok.stoi),
                               max_tokens=args.reply,
                               temperature=args.temp, top_k=args.topk)
        print(f"Kamu: {one_shot}")
        print(f"Fozan: {reply}")
        return

    while True:
        try:
            user = input("Kamu: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user.lower() in ("keluar", "exit", "quit"):
            break

        reply = generate_reply(model, tok,
                               build_prompt(user, tok.stoi),
                               max_tokens=args.reply,
                               temperature=args.temp, top_k=args.topk)
        print(f"Fozan: {reply}\n")


if __name__ == "__main__":
    main()
