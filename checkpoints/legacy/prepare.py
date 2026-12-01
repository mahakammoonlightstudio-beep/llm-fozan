"""
prepare.py — Parse dataset Fozan -> data/ (vocab + corpus)

Membaca SEMUA file 'fozan_mini_*_dataset.txt' di folder ini
(saat ini: conversation + mathematics) dan menggabungkannya
menjadi satu corpus training.

Output:
  data/corpus.txt : seluruh contoh diformat untuk training
  data/vocab.json : char-level vocab + mapping

Pakai file tertentu saja:
  python prepare.py fozan_mini_mathematics_dataset.txt
"""
import glob
import json
import os
import re
import sys

OUT_DIR = "data"
BLOCK = "=" * 60

# Token spesial (sebagai string biasa, model char-level mempelajarinya)
USER_OPEN = "<USER>"
ASST_OPEN = "<ASST>"
END = "<END>"

# Regex umum: satu blok berisi "USER: ..." lalu "ASSISTANT: ..."
PAIR_RE = re.compile(r"^USER:\s*(.+?)\s*ASSISTANT:\s*(.+?)\s*$",
                     flags=re.S | re.M)


def parse_dataset(path: str):
    """Parse pasangan 'USER: ... / ASSISTANT: ...' dari file dataset.

    Mendukung kedua format:
      - fozan_mini_conversation_dataset.txt  (blok CONVERSATION NNN)
      - fozan_mini_mathematics_dataset.txt   (blok [NNN] + CATEGORY)
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()

    pairs = []
    for block in text.split(BLOCK):
        for m in PAIR_RE.finditer(block.strip()):
            user, assistant = m.group(1).strip(), m.group(2).strip()
            if user and assistant:
                pairs.append((user, assistant))
    return pairs


def build_corpus(pairs):
    """Gabungkan jadi satu corpus: <USER> q <END> <ASST> a <END> (satu per baris)."""
    convos = []
    for user, assistant in pairs:
        convos.append(f"{USER_OPEN} {user} {END} {ASST_OPEN} {assistant} {END}")
    return "\n".join(convos)


def build_vocab(corpus: str):
    """Char-level vocab: semua karakter unik di corpus + newline."""
    chars = sorted(set(corpus))
    # pastikan newline ada
    if "\n" not in chars:
        chars.append("\n")
    itos = chars
    stoi = {c: i for i, c in enumerate(itos)}
    return itos, stoi


def main():
    # default: semua dataset fozan_mini_* yang ada di folder ini
    # atau tentukan file eksplisit: python prepare.py <file1.txt> <file2.txt>
    sources = sys.argv[1:] or sorted(glob.glob("fozan_mini_*_dataset.txt"))
    if not sources:
        raise SystemExit("Tidak ada file dataset (fozan_mini_*_dataset.txt) ditemukan.")

    all_pairs = []
    for src in sources:
        pairs = parse_dataset(src)
        print(f"{src} : {len(pairs)} contoh")
        all_pairs.extend(pairs)
    if not all_pairs:
        raise SystemExit("Tidak ada pasangan USER/ASSISTANT ditemukan.")

    corpus = build_corpus(all_pairs)
    itos, stoi = build_vocab(corpus)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "corpus.txt"), "w", encoding="utf-8") as f:
        f.write(corpus)
    with open(os.path.join(OUT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"itos": itos, "stoi": stoi, "special": {
            "user_open": USER_OPEN, "asst_open": ASST_OPEN, "end": END
        }}, f, ensure_ascii=False, indent=2)

    print(f"Total contoh    : {len(all_pairs)}")
    print(f"Karakter corpus : {len(corpus):,}")
    print(f"Vocab (chars)   : {len(itos)}")
    print(f"Output          -> {OUT_DIR}/corpus.txt, {OUT_DIR}/vocab.json")


if __name__ == "__main__":
    main()
