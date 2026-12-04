"""
scripts/build_meme_dataset.py — unduh & kurasi dataset meme Indonesia.

Sumber:
  wittalistiyaningrum/corpus-image-meme-indonesia (Hugging Face, MIT)
  https://huggingface.co/datasets/wittalistiyaningrum/corpus-image-meme-indonesia

Output:
  data/datasets/meme_id.txt       pasangan SFT + GROUP per meme
  data/extra/meme_corpus.txt      teks mentah (hanya grup train) untuk pretraining
  data/prepared/meme_eval.jsonl   tugas evaluasi dari grup validasi (held-out)
  data/prepared/meme_split.json   manifest grup train/val (satu sumber kebenaran)
  data/prepared/meme_build_report.json statistik kurasi

Pemakaian:
  python scripts/build_meme_dataset.py
  python scripts/build_meme_dataset.py --limit 200      (batasi 200 baris mentah)
  python scripts/build_meme_dataset.py --no-download     (pakai file lokal)

Setelah data berubah, WAJIB jalankan:
  python scripts/prepare.py
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

from fozan.config import (  # noqa: E402
    DATASET_DIR, MEME_DATASET_FILE, MEME_EVAL_FILE, MEME_EXTRA_FILE,
    MEME_SPLIT_FILE, MODEL_ID, PREPARED_DIR, RAW_DIR, SPLIT_SEED,
    VAL_FRACTION,
)
from fozan.meme_core import CORE_EXAMPLES  # noqa: E402
from fozan.meme_data import (  # noqa: E402
    build_eval_tasks, build_sft, curate_rows, split_rows, write_eval,
    write_extra, write_sft, write_split_manifest,
)

SOURCE_URL = ("https://huggingface.co/datasets/wittalistiyaningrum/"
              "corpus-image-meme-indonesia/resolve/main/labeled_image.csv")
RAW_FILE = RAW_DIR / "corpus-image-meme-indonesia.csv"

HEADER = f"""# {MODEL_ID} — dataset SFT meme Indonesia (hasil kurasi otomatis)
# Sumber: wittalistiyaningrum/corpus-image-meme-indonesia (Hugging Face, MIT)
# Jangan edit manual; bangun ulang dengan: python scripts/build_meme_dataset.py
# Satu blok = satu pasangan. GROUP menandai meme asal (split per-grup)."""


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Data] mengunduh {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "fozan-meme/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    path.write_bytes(data)
    print(f"[Data] tersimpan {path} ({len(data):,} bytes)")


def main():
    ap = argparse.ArgumentParser(description="Kurasi dataset meme Indonesia")
    ap.add_argument("--download", dest="download", action="store_true",
                    default=True, help="unduh CSV dari Hugging Face (default)")
    ap.add_argument("--no-download", dest="download", action="store_false")
    ap.add_argument("--limit", type=int, default=0,
                    help="batasi jumlah baris mentah (untuk debug)")
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--max-question", type=int, default=460)
    ap.add_argument("--max-answer", type=int, default=300)
    ap.add_argument("--eval-per-kind", type=int, default=40)
    args = ap.parse_args()

    if args.download or not RAW_FILE.exists():
        if not args.download:
            raise SystemExit(
                f"{RAW_FILE} tidak ada. Jalankan tanpa --no-download atau "
                f"unduh manual dari {SOURCE_URL}")
        download(SOURCE_URL, RAW_FILE)

    # Jangan campur dataset meme dengan file contoh/umum: model harus fokus.
    others = sorted(p.name for p in DATASET_DIR.glob("*.txt")
                    if p.name != MEME_DATASET_FILE.name)
    if others:
        raise SystemExit(
            f"Ada file dataset lain di {DATASET_DIR}: {others}\n"
            f"Pindahkan ke data/disabled/ supaya model hanya belajar meme.")

    rows, stats = curate_rows(RAW_FILE, args.limit)
    if not rows:
        raise SystemExit("Tidak ada baris lolos kurasi.")
    train_groups, val_groups = split_rows(rows, args.val_fraction, SPLIT_SEED)
    # Contoh obrolan inti wajib di train: perilaku dasar tidak boleh hilang ke
    # validasi dan split finetune harus sama persis dengan split evaluasi.
    train_groups |= {g for g, _, _ in CORE_EXAMPLES}
    if not val_groups:
        raise SystemExit("Validasi kosong; tambah data atau turunkan --val-fraction.")

    triples, pair_stats = build_sft(
        rows, args.max_question, args.max_answer)
    eval_tasks = build_eval_tasks(rows, val_groups, args.eval_per_kind)

    n = write_sft(MEME_DATASET_FILE, triples, HEADER)
    n_extra = write_extra(MEME_EXTRA_FILE, rows, train_groups)
    n_eval = write_eval(MEME_EVAL_FILE, eval_tasks)
    write_split_manifest(MEME_SPLIT_FILE, train_groups, val_groups,
                         SPLIT_SEED, args.val_fraction)

    # ---- validasi output ----
    problems = []
    for group, user, assistant in triples:
        if "\n" in user or "\n" in assistant:
            problems.append(f"newline di {group}")
        if len(user) > args.max_question:
            problems.append(f"pertanyaan > {args.max_question}: {group}")
        if len(assistant) > args.max_answer:
            problems.append(f"jawaban > {args.max_answer}: {group}")
    val_triples = [t for t in triples if t[0] in val_groups]
    if not val_triples:
        problems.append("tidak ada pasangan validasi")
    if problems:
        raise SystemExit("Output tidak valid:\n  - " + "\n  - ".join(problems[:10]))

    topics = Counter(r.topic for r in rows if r.topic)
    templates = Counter(r.template for r in rows if r.template)
    report = {
        "model": MODEL_ID,
        "source": {
            "dataset": "wittalistiyaningrum/corpus-image-meme-indonesia",
            "url": SOURCE_URL,
            "license": "MIT",
        },
        "filter": {
            "labels": sorted({"non toxic", "neutral", "netral"}),
            "alignment": "jaccard >= 0.055 dan minimal 2 kata konten sama",
            "blocked": "kata kasar, seksual, kekerasan, politik, agama",
        },
        "stats": stats,
        "pairs": pair_stats,
        "split": {
            "seed": SPLIT_SEED,
            "val_fraction": args.val_fraction,
            "groups_total": len(train_groups) + len(val_groups),
            "groups_train": len(train_groups),
            "groups_val": len(val_groups),
            "sft_total": n,
            "sft_train": len(triples) - len(val_triples),
            "sft_val": len(val_triples),
        },
        "topics": dict(topics.most_common(12)),
        "templates": dict(templates.most_common(12)),
        "outputs": {
            "sft": str(MEME_DATASET_FILE.relative_to(ROOT)),
            "extra": str(MEME_EXTRA_FILE.relative_to(ROOT)),
            "eval": str(MEME_EVAL_FILE.relative_to(ROOT)),
        },
        "chars": {
            "sft": sum(len(u) + len(a) for _, u, a in triples),
            "extra": MEME_EXTRA_FILE.stat().st_size,
        },
    }
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    (PREPARED_DIR / "meme_build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"Baris mentah          : {stats['raw']}")
    print(f"Label aman            : {stats['safe_label']}")
    print(f"Diblokir              : {stats['blocked']}")
    print(f"Tidak lengkap         : {stats['incomplete']}")
    print(f"Duplikat              : {stats['duplicate']}")
    print(f"Bukan meme            : {stats['not_meme']}")
    print(f"Bersih                : {stats['clean']}")
    print(f"  selaras (SFT)       : {stats['aligned']}")
    print(f"  punya kutipan teks  : {stats['quotes']}")
    print(f"Grup meme             : {len(train_groups) + len(val_groups)} "
          f"(train {len(train_groups)} / val {len(val_groups)})")
    print(f"Pasangan SFT          : {n} "
          f"(train {len(triples) - len(val_triples)} / val {len(val_triples)})")
    print(f"Korpus pretrain       : {n_extra} dokumen "
          f"({report['chars']['extra']:,} bytes)")
    print(f"Tugas evaluasi        : {n_eval}")
    print(f"Topik teratas         : {dict(topics.most_common(6))}")
    print(f"Output                : {MEME_DATASET_FILE}")
    print(f"                        {MEME_EXTRA_FILE}")
    print(f"                        {MEME_EVAL_FILE}")
    print(f"                        {MEME_SPLIT_FILE}")
    print("\nLanjut: python scripts/prepare.py")


if __name__ == "__main__":
    main()
