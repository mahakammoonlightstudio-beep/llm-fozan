"""
scripts/prepare.py — Tahap 0: latih tokenizer BPE subword (sekali saja).

Output:
  data/prepared/vocab.json   <- SATU vocab untuk pretrain & finetune

Yang dilakukan:
  1. Baca semua pasangan USER/ASSISTANT dari data/datasets/*.txt, dokumen
     raw-nya, dan korpus meme tambahan data/extra/*.txt.
  2. Latih BPE dari SEMUA teks itu: karakter dasar + merge sampai target
     vocab 1536. Kata umum Indonesia jadi SATU token.
  3. Simpan vocab.json (itos, stoi, merges) + laporan kompresi.

Pemakaian:
  python scripts/prepare.py
  python scripts/prepare.py --vocab 2048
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

from fozan.config import (  # noqa: E402
    DEFAULT_VOCAB_SIZE, DISABLED_DIR, EXTRA_DIR, MODEL_CONTEXT,
    SPECIAL_TOKENS, VOCAB_FILE, ModelConfig,
)
from fozan.data import (  # noqa: E402
    dataset_files, describe, extra_documents, load_examples, parse_dataset,
    raw_documents,
)
from fozan.tokenizer import Tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Latih tokenizer BPE Fozan")
    ap.add_argument("--vocab", type=int, default=DEFAULT_VOCAB_SIZE,
                    help="ukuran vocab target (default %(default)s)")
    args = ap.parse_args()

    files = dataset_files()
    pairs = load_examples(files)
    docs = raw_documents(files)
    extras = extra_documents()

    # vocab harus mencakup: teks pasangan (dipakai finetune), teks mentah,
    # DAN korpus tambahan supaya kata umum semua terwakili.
    texts = [u for u, _ in pairs] + [a for _, a in pairs] + docs + extras
    print(f"[Prepare] melatih BPE: {len(pairs)} contoh percakapan, "
          f"{len(docs)} blok dataset, {len(extras)} dokumen extra, "
          f"target vocab {args.vocab} ...")
    tok = Tokenizer.build(texts, vocab_size=args.vocab)

    VOCAB_FILE.parent.mkdir(parents=True, exist_ok=True)
    tok.save(VOCAB_FILE, meta={
        "files": [f.name for f in files],
        "extra": [EXTRA_DIR.name],
        "contoh": len(pairs),
        "documents": len(docs),
        "extra_docs": len(extras),
        "merges": len(tok.merges),
    })

    cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=MODEL_CONTEXT)
    stats = describe(pairs, tok, cfg)

    n_merges = len(tok.merges)
    print("\nDataset      :")
    for f in files:
        print(f"  {f.name:22s} {len(parse_dataset(f)):3d} contoh")
    if extras:
        for p in sorted(EXTRA_DIR.glob("*.txt")):
            print(f"  extra: {p.name} (BPE & pretrain saja)")
    print(f"Contoh       : {len(pairs)} pasangan USER/ASSISTANT")
    print(f"Vocab        : {tok.vocab_size} token "
          f"({len(SPECIAL_TOKENS)} spesial + {tok.vocab_size - len(SPECIAL_TOKENS)} subword)")
    print(f"Merge BPE    : {n_merges}")
    print(f"Token/contoh : min {stats['token_terpendek']} | rata-rata "
          f"{stats['token_rata2']} | max {stats['token_terpanjang']}")
    print(f"Kompresi     : {stats['char_rata2']} karakter/contoh -> "
          f"{stats['token_rata2']} token ({stats['kompresi']}x lebih pendek)")
    print(f"Konteks model: {cfg.block_size} | semua contoh muat: "
          f"{'ya' if stats['muat_semua'] else 'TIDAK — naikkan block_size'}")
    ignored = sorted(DISABLED_DIR.glob("*.txt")) if DISABLED_DIR.exists() else []
    if ignored:
        print(f"Disisihkan   : {', '.join(p.name for p in ignored)} "
              f"(tidak ikut vocab & training)")
    print(f"Output       : {VOCAB_FILE}")

    # bukti tidak ada teks hilang + tampilkan contoh tokenisasi
    corpus = "\n\n".join(docs + extras)
    encoded = tok.encode(corpus, strict=True)
    print(f"Cek vocab    : {len(corpus):,} karakter -> {len(encoded):,} token "
          f"(0 karakter dibuang)")
    demo = tok.encode("Siapa nama kamu? Saya asisten kecil yang dilatih dari nol.")
    print(f"Contoh       : \"Siapa nama kamu? ...\" -> {len(demo)} token: "
          f"{[tok.itos[i] for i in demo]}")
    print("\nLanjut: python scripts/pretrain.py  (opsional)  lalu  python scripts/finetune.py")


if __name__ == "__main__":
    main()
