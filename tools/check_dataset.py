"""
tools/check_dataset.py — pemeriksa kualitas dataset (tanpa training).

Menjalankan ini sebelum training mencegah masalah paling mahal: contoh
terlalu panjang, pertanyaan duplikat, jawaban kosong, atau karakter asing
yang tidak sengaja masuk.

Pemakaian:
  python tools/check_dataset.py
  python tools/check_dataset.py data/datasets/conversation.txt
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.config import DATASET_DIR, DISABLED_DIR, MODEL_CONTEXT  # noqa: E402
from fozan.data import dataset_files, load_examples, parse_dataset  # noqa: E402

MAX_ANSWER = 220


def main(paths):
    files = [Path(p) for p in paths] if paths else dataset_files()
    problems = []

    for path in files:
        pairs = parse_dataset(path)
        print(f"\n== {path.name} ==")
        print(f"  contoh         : {len(pairs)}")
        if not pairs:
            problems.append(f"{path.name}: tidak ada pasangan USER/ASSISTANT")
            continue

        questions = [re.sub(r"\s+", " ", q.strip().lower()) for q, _ in pairs]
        dup = [q for q, n in Counter(questions).items() if n > 1]
        answers = [a for _, a in pairs]
        empty = [q for q, a in pairs if len(a.strip()) < 3]
        long_ans = [(len(a), q) for q, a in pairs if len(a) > MAX_ANSWER]

        print(f"  pertanyaan unik : {len(set(questions))}")
        print(f"  jawaban         : min {min(map(len, answers))} | rata-rata "
              f"{round(sum(map(len, answers)) / len(answers))} | max {max(map(len, answers))} karakter")
        chars = set("".join(q + a for q, a in pairs))
        non_ascii = sorted(c for c in chars if ord(c) > 127)
        print(f"  karakter unik   : {len(chars)}"
              f"{' | non-ascii: ' + repr(non_ascii) if non_ascii else ''}")

        if dup:
            problems.append(f"{path.name}: {len(dup)} pertanyaan duplikat "
                            f"(contoh: {dup[0][:50]})")
        if empty:
            problems.append(f"{path.name}: {len(empty)} jawaban kosong/terlalu pendek")
        if long_ans:
            problems.append(f"{path.name}: {len(long_ans)} jawaban > {MAX_ANSWER} karakter "
                            f"(terpanjang {max(long_ans)[0]})")
        if non_ascii:
            problems.append(f"{path.name}: karakter non-ASCII {non_ascii} akan masuk vocab")

    ignored = sorted(DISABLED_DIR.glob("*.txt")) if DISABLED_DIR.exists() else []
    if ignored:
        print(f"\nDisisihkan (tidak dibaca prepare.py): "
              f"{', '.join(p.name for p in ignored)}")

    total = len(load_examples(files))
    if total < 50:
        problems.append(f"total contoh hanya {total}; target minimal 200-500")
    print(f"\nTotal contoh aktif: {total} | konteks model {MODEL_CONTEXT} karakter")

    if problems:
        print("\nMASALAH:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nTidak ada masalah yang terdeteksi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
