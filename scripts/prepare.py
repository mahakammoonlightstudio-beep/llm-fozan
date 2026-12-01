"""
scripts/prepare.py — Tahap 0: siapkan dataset & vocab (sekali saja).

Output:
  data/prepared/vocab.json   <- SATU vocab untuk pretrain & finetune
                                 (dulu pretrain membuat vocab sendiri, sehingga
                                 '<' dan '>' tidak ada dan marker ter-encode
                                 jadi "USER"/"END" — bug yang sekarang hilang)

Pemakaian:
  python scripts/prepare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

from fozan.config import (  # noqa: E402
    DISABLED_DIR, ModelConfig, SPECIAL_TOKENS, VOCAB_FILE,
)
from fozan.data import (  # noqa: E402
    dataset_files, describe, load_examples, parse_dataset, raw_documents,
)
from fozan.tokenizer import Tokenizer  # noqa: E402


def main():
    files = dataset_files()
    pairs = load_examples(files)
    docs = raw_documents(files)

    # vocab harus mencakup: teks pasangan (dipakai finetune) DAN teks mentah
    # (dipakai pretrain) supaya tidak ada karakter yang hilang diam-diam.
    texts = [u for u, _ in pairs] + [a for _, a in pairs] + docs
    tok = Tokenizer.build(texts)
    VOCAB_FILE.parent.mkdir(parents=True, exist_ok=True)
    tok.save(VOCAB_FILE, meta={"files": [f.name for f in files],
                               "contoh": len(pairs),
                               "documents": len(docs)})

    cfg = ModelConfig(vocab_size=tok.vocab_size)
    stats = describe(pairs, tok, cfg)

    print("Dataset      :")
    for f in files:
        print(f"  {f.name:22s} {len(parse_dataset(f)):3d} contoh")
    print(f"Contoh       : {len(pairs)} pasangan USER/ASSISTANT")
    print(f"Dokumen      : {len(docs)} blok teks mentah (referensi; "
          f"pretraining memakai format chat)")
    print(f"Vocab        : {tok.vocab_size} token "
          f"({len(SPECIAL_TOKENS)} spesial + {tok.vocab_size - len(SPECIAL_TOKENS)} karakter)")
    print(f"Token/contoh : min {stats['token_terpendek']} | rata-rata "
          f"{stats['token_rata2']} | max {stats['token_terpanjang']}")
    print(f"Konteks model: {cfg.block_size} | semua contoh muat: "
          f"{'ya' if stats['muat_semua'] else 'TIDAK — naikkan block_size'}")
    ignored = sorted(DISABLED_DIR.glob("*.txt")) if DISABLED_DIR.exists() else []
    if ignored:
        print(f"Disisihkan   : {', '.join(p.name for p in ignored)} "
              f"(folder {DISABLED_DIR.name}/, tidak ikut vocab & training)")
    print(f"Output       : {VOCAB_FILE}")

    # bukti tidak ada karakter hilang
    corpus = "\n\n".join(docs)
    encoded = tok.encode(corpus, strict=True)
    print(f"Cek vocab    : {len(corpus):,} karakter -> {len(encoded):,} token "
          f"(0 karakter dibuang)")
    print("\nLanjut: python scripts/pretrain.py  (opsional)  lalu  python scripts/finetune.py")


if __name__ == "__main__":
    main()
