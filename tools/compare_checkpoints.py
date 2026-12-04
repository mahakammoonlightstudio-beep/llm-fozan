"""
tools/compare_checkpoints.py — pilih checkpoint dari eval held-out.

Dipakai setelah finetune dengan `--save-epochs`: semua checkpoint epoch
dibandingkan pada tugas meme held-out yang sama dengan tools/eval_meme.py,
lalu kandidat terbaik disalin ke path rilis.

Catatan: evaluasi ini memakai tugas held-out dari training, tetapi memilih
checkpoint berdasarkan skor tersebut membuat skor kandidat terpilih sedikit
optimistis. Gunakan perbandingan ini untuk memilih varian, bukan sebagai
klaim generalisasi independen.

Pemakaian:
  python tools/compare_checkpoints.py --dir checkpoints/epochs
  python tools/compare_checkpoints.py --dir checkpoints/epochs --device cuda \
      --epochs 1,2,4,8,16,32,60 --copy-best checkpoints/fozan_mini_meme_best.pt
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

from fozan.chat import generate_answer  # noqa: E402
from fozan.config import MEME_EVAL_FILE  # noqa: E402
from fozan.trainer import load_checkpoint  # noqa: E402
from tools.eval_meme import normalize, token_f1  # noqa: E402

EPOCH_RE = re.compile(r"_epoch(\d+)\.pt$")


def epoch_of(path: Path):
    match = EPOCH_RE.search(path.name)
    return int(match.group(1)) if match else None


def main():
    ap = argparse.ArgumentParser(
        description="Bandingkan checkpoint epoch pada eval meme held-out")
    ap.add_argument("--dir", type=Path, default=ROOT / "checkpoints/epochs",
                    help="folder berisi checkpoint per epoch")
    ap.add_argument("--checkpoint", type=Path, action="append", default=[],
                    help="checkpoint tambahan (boleh diulang)")
    ap.add_argument("--epochs", default="",
                    help="filter epoch, mis. 1,2,4,8,16,32,60")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0,
                    help="batasi jumlah tugas eval (0 = semua)")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--metric", choices=("f1", "exact", "contain"),
                    default="f1", help="metrik pemilihan")
    ap.add_argument("--min-probe", type=float, default=None,
                    help="abaikan checkpoint dengan probe di bawah nilai ini "
                         "(mis. 0.4 = 6/14); mencegah checkpoint yang bagus di "
                         "eval tetapi rusak saat obrolan")
    ap.add_argument("--copy-best", type=Path, default=None,
                    help="salin checkpoint terbaik ke path ini")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="simpan ranking lengkap sebagai JSON")
    args = ap.parse_args()

    if not MEME_EVAL_FILE.exists():
        raise SystemExit(
            f"Tugas evaluasi tidak ada: {MEME_EVAL_FILE}\n"
            "Jalankan: python scripts/build_meme_dataset.py --no-download")

    paths = list(args.checkpoint)
    if args.dir.exists():
        paths.extend(args.dir.glob("*.pt"))
    paths = sorted({p for p in paths if p.exists()},
                   key=lambda p: (epoch_of(p) is None, epoch_of(p) or 0, p.name))
    wanted = {int(x) for x in args.epochs.split(",") if x.strip()}
    if wanted:
        paths = [p for p in paths if epoch_of(p) in wanted]
    if not paths:
        raise SystemExit(
            f"Tidak ada checkpoint di {args.dir} (filter epoch: {args.epochs!r}).")

    tasks = [json.loads(line) for line in
             MEME_EVAL_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"[Compare] {len(paths)} checkpoint | {len(tasks)} tugas | "
          f"device {args.device} | pilih {args.metric}", flush=True)

    results = []
    for i, path in enumerate(paths, 1):
        model, tok, meta = load_checkpoint(path, device=args.device)
        exact = f1 = contain = 0.0
        for task in tasks:
            pred = generate_answer(
                model, tok, task["prompt"], temperature=0.01, top_k=1,
                top_p=1.0, repetition_penalty=1.25,
                max_new_tokens=args.max_new_tokens)
            ref = task["reference"]
            exact += int(normalize(pred) == normalize(ref))
            f1 += token_f1(pred, ref)
            contain += int(normalize(ref) in normalize(pred))
        n = max(len(tasks), 1)
        row = {
            "path": str(path),
            "epoch": epoch_of(path),
            "val": meta.get("val", meta.get("selected_val",
                                            meta.get("final_val"))),
            "probe": meta.get("probe_score"),
            "exact": exact / n,
            "f1": f1 / n,
            "contain": contain / n,
            "n": len(tasks),
        }
        results.append(row)
        print(f"[{i:2d}/{len(paths)}] {path.name:38s} "
              f"epoch={str(row['epoch']):>3s} "
              f"val={row['val'] if row['val'] is not None else float('nan'):.4f} "
              f"probe={row['probe'] if row['probe'] is not None else float('nan'):.3f} "
              f"exact={row['exact']*100:5.1f}% "
              f"F1={row['f1']*100:5.1f}% "
              f"contain={row['contain']*100:5.1f}%", flush=True)

    results.sort(key=lambda r: (r[args.metric], r["f1"]), reverse=True)
    eligible = results
    if args.min_probe is not None:
        eligible = [r for r in results
                    if r["probe"] is not None and r["probe"] >= args.min_probe]
        if not eligible:
            raise SystemExit(
                f"Tidak ada checkpoint dengan probe >= {args.min_probe:.2f}.")
    best = eligible[0]
    eligible_paths = {r["path"] for r in eligible}
    print("\n[Compare] peringkat:")
    for r in results:
        mark = "" if r["path"] in eligible_paths else "  (probe < min)"
        print(f"  epoch {str(r['epoch']):>3s} | {args.metric} "
              f"{r[args.metric]*100:5.1f}% | F1 {r['f1']*100:5.1f}% | "
              f"probe {r['probe'] if r['probe'] is not None else float('nan'):.3f} | "
              f"{Path(r['path']).name}{mark}")
    print(f"\n[Compare] TERBAIK: epoch {best['epoch']} | "
          f"{args.metric} {best[args.metric]*100:.1f}% | "
          f"F1 {best['f1']*100:.1f}% | {best['path']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"metric": args.metric, "min_probe": args.min_probe,
                        "selected": best["path"], "n": len(tasks),
                        "results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"[Compare] ranking -> {args.json_out}")
    if args.copy_best:
        args.copy_best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best["path"], args.copy_best)
        print(f"[Compare] checkpoint terbaik -> {args.copy_best}")


if __name__ == "__main__":
    main()
