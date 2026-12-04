"""
tools/check_dataset.py (v3) — periksa dataset SEBELUM training.

Yang diperiksa (tanpa vocab): format blok, pasangan USER/ASSISTANT yang
rusak (contoh: salah tulis "ASSISTENT:"), duplikat pertanyaan, jawaban
kosong, panjang jawaban, dan tanda typo marker.

Kalau data/prepared/vocab.json sudah ada, ditambah juga statistik token
BPE per contoh supaya langsung terlihat apakah semua muat konteks.

Pemakaian:
  python tools/check_dataset.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

from fozan.config import (  # noqa: E402
    DATASET_DIR, EXTRA_DIR, MEME_EVAL_FILE, MEME_SPLIT_FILE, MODEL_CONTEXT,
    VOCAB_FILE,
)
from fozan.data import (  # noqa: E402
    BLOCK_SEP, dataset_files, load_examples_grouped, load_group_split,
    parse_dataset,
)
from fozan.probes import PROBES  # noqa: E402

TYPO_MARKERS = ("ASSISTENT:", "USER :", "ASST:", "ASSISTAN:")


def main():
    files = dataset_files()
    all_pairs, problems = [], []

    print(f"Dataset ({len(files)} file):")
    for f in files:
        text = f.read_text(encoding="utf-8")
        pairs = parse_dataset(f)
        all_pairs.extend(pairs)

        blocks = [b.strip() for b in text.split(BLOCK_SEP) if b.strip()]
        n_blocks = len([b for b in blocks if "USER:" in b])
        n_ok = len(pairs)
        for b in blocks:
            if "USER:" not in b:
                continue  # header dokumentasi (sebelum separator pertama)
            if not re.search(r"^USER:[ \t]*.+\nASSISTANT:[ \t]*.+", b, re.S | re.M):
                first = b.splitlines()[0] if b.splitlines() else ""
                problems.append(f"{f.name}: blok USER tanpa jawaban lengkap "
                                f"(baris pertama: {first[:50]!r})")

        for marker in TYPO_MARKERS:
            if marker in text:
                problems.append(f"{f.name}: ada marker {marker!r} — cek typo!")

        print(f"  {f.name:24s} {n_ok:3d}/{n_blocks:3d} blok valid")

    if EXTRA_DIR.exists():
        extras = sorted(EXTRA_DIR.glob("*.txt"))
        for p in extras:
            print(f"  extra: {p.name} ({p.stat().st_size:,} bytes, BPE & pretrain saja)")

    print(f"\nTotal contoh percakapan: {len(all_pairs)}")

    # ---- split manifest & kebocoran evaluasi ----
    _, group_ids = load_examples_grouped(files)
    sft_groups = {g for g in group_ids if g}
    if MEME_SPLIT_FILE.exists():
        train_groups, val_groups = load_group_split(MEME_SPLIT_FILE)
        print(f"Split manifest: {len(train_groups)} grup train | "
              f"{len(val_groups)} grup val")
        missing = sft_groups - train_groups - val_groups
        val_sft = sft_groups & val_groups
        print(f"Grup SFT: {len(sft_groups)} | di validasi: {len(val_sft)}")
        if missing:
            problems.append(
                f"{len(missing)} grup SFT tidak ada di manifest: "
                f"{sorted(missing)[:3]}")
        if not val_sft:
            problems.append("tidak ada grup SFT di validasi")
        if MEME_EVAL_FILE.exists():
            tasks = [json.loads(line) for line in
                     MEME_EVAL_FILE.read_text(encoding="utf-8").splitlines()
                     if line.strip()]
            eval_groups = {t["group"] for t in tasks}
            leaks = eval_groups & train_groups
            outside = eval_groups - val_groups
            print(f"Tugas eval: {len(tasks)} | grup {len(eval_groups)} | "
                  f"bocor ke train: {len(leaks)}")
            if leaks:
                problems.append(
                    f"{len(leaks)} grup eval masuk train: {sorted(leaks)[:3]}")
            if outside:
                problems.append(
                    f"{len(outside)} grup eval di luar manifest val: "
                    f"{sorted(outside)[:3]}")
            eval_prompts = {t["prompt"].strip().lower() for t in tasks}
            # Prompt eval boleh sama dengan contoh VALIDASI (dua-duanya
            # held-out); yang berbahaya hanya prompt yang masuk TRAIN.
            train_prompts = {
                u.strip().lower()
                for (u, _), g in zip(all_pairs, group_ids) if g in train_groups
            }
            prompt_leaks = eval_prompts & train_prompts
            if prompt_leaks:
                problems.append(
                    f"{len(prompt_leaks)} prompt eval muncul di SFT: "
                    f"{sorted(prompt_leaks)[:2]}")
    else:
        print("(manifest split belum ada — jalankan build_meme_dataset.py)")

    # ---- probe harus held-out dari SEMUA split SFT ----
    sft_questions = {" ".join(q.lower().split()) for q, _ in all_pairs}
    probe_leaks = [q for q, _ in PROBES
                   if " ".join(q.lower().split()) in sft_questions]
    print(f"Probe held-out            : {len(PROBES) - len(probe_leaks)}/{len(PROBES)}")
    if probe_leaks:
        problems.append(f"probe muncul di SFT: {probe_leaks[:3]}")

    # ---- duplikat ----
    dup_q = [q for q, n in Counter(q for q, _ in all_pairs).items() if n > 1]
    dup_pair = [q for q, n in
                Counter((q, a) for q, a in all_pairs).items() if n > 1]
    print(f"Pertanyaan duplikat       : {len(dup_q)}")
    print(f"Pasangan duplikat persis  : {len(dup_pair)}")
    if dup_pair:
        for q in sorted(dup_pair)[:5]:
            problems.append(f"pasangan duplikat persis: {q[0][:60]!r}")
    # pertanyaan sama dengan jawaban BERBEDA itu wajar (parafrase intent v3)

    # ---- jawaban ----
    empty_a = [q for q, a in all_pairs if not a.strip()]
    too_long_a = [(len(a), q) for q, a in all_pairs if len(a) > 300]
    echo_a = [(q, a) for q, a in all_pairs if a.lower() in q.lower()]
    if empty_a:
        problems.append(f"jawaban kosong: {[q[:40] for q in empty_a[:3]]}")
    if too_long_a:
        problems.append(f"jawaban > 300 karakter: {len(too_long_a)} contoh "
                        f"(terpanjang {max(too_long_a)[0]}: {max(too_long_a)[1][:40]!r})")
    if echo_a:
        problems.append(f"jawaban mengulang pertanyaan: {len(echo_a)} contoh "
                        f"(mis. {echo_a[0][1][:40]!r})")

    lens = [len(a) for _, a in all_pairs]
    print(f"Panjang jawaban: min {min(lens)} | rata-rata {round(sum(lens)/len(lens))} "
          f"| max {max(lens)} karakter")

    # ---- token BPE kalau vocab sudah ada ----
    if VOCAB_FILE.exists():
        from fozan.config import ModelConfig
        from fozan.data import describe
        from fozan.tokenizer import Tokenizer
        tok = Tokenizer.load(VOCAB_FILE)
        cfg = ModelConfig(vocab_size=tok.vocab_size)
        stats = describe(all_pairs, tok, cfg)
        print(f"\nToken BPE     : min {stats['token_terpendek']} | rata-rata "
              f"{stats['token_rata2']} | max {stats['token_terpanjang']} "
              f"(kompresi {stats['kompresi']}x)")
        print(f"Konteks {MODEL_CONTEXT}: semua contoh muat: "
              f"{'YA' if stats['muat_semua'] else 'TIDAK'}")
        if not stats["muat_semua"]:
            problems.append(f"ada contoh > konteks {MODEL_CONTEXT} token BPE")
    else:
        print("\n(vocab.json belum ada — jalankan scripts/prepare.py untuk "
              "statistik token BPE)")

    print("\n" + "=" * 60)
    if problems:
        print(f"MASALAH ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("Dataset sehat — siap dilatih.")
    print("Lanjut: python scripts/prepare.py")


if __name__ == "__main__":
    main()
