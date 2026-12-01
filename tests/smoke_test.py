"""
tests/smoke_test.py — verifikasi cepat TANPA training (bobot acak).

Yang diuji:
  1. tokenizer: token spesial jadi satu token, round-trip aman
  2. mask fine-tuning benar-benar menunjuk token jawaban
  3. semua contoh dataset muat konteks (bug 25 dari 86 contoh hilang)
  3b. pretraining memakai format chat yang sama dengan fine-tuning
  3c. satu epoch menyentuh setiap contoh tepat sekali
  4. forward + loss + mask jalan
  5. KV-cache menghasilkan logits identik dengan hitung-ulang penuh
  6. fallback sliding window saat konteks penuh
  7. quantisasi INT8 tetap bisa generate
  8. kecepatan KV-cache diukur dan dicetak (bisa lebih cepat, bisa noise)
  9. checkpoint bisa disimpan/dimuat dan ChatEngine menjawab tanpa marker bocor
 10. loop training kering 2 langkah: epoch, EMA, jadwal LR, checkpoint
 11. probe generasi held-out + pemilihan checkpoint lewat probe

Pemakaian:
  python tests/smoke_test.py
"""
from __future__ import annotations

import math
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fozan.console import enable_utf8  # noqa: E402

enable_utf8()

import torch  # noqa: E402

from fozan.config import ModelConfig, VOCAB_FILE  # noqa: E402
from fozan.chat import finish_answer, generate_answer  # noqa: E402
from fozan.dpo import dpo_loss  # noqa: E402
from fozan.reward import score_answer  # noqa: E402
from fozan.data import (  # noqa: E402
    batch_windows, chat_stream, encode_examples, epoch_batches, fixed_windows,
    load_examples, pad_batch, sample_batch, sort_by_length,
)
from fozan.model import FozanGPT  # noqa: E402
from fozan.probes import PROBES, score_probes  # noqa: E402
from fozan.tokenizer import Tokenizer  # noqa: E402
from fozan.trainer import (  # noqa: E402
    load_checkpoint, plan_steps, run_training, save_checkpoint,
)

torch.manual_seed(0)
ok = True


def check(name, condition, detail=""):
    global ok
    ok = ok and bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' | ' + detail if detail else ''}")


def main():
    if not VOCAB_FILE.exists():
        raise SystemExit("vocab.json belum ada. Jalankan: python scripts/prepare.py")
    tok = Tokenizer.load(VOCAB_FILE)
    cfg = ModelConfig(vocab_size=tok.vocab_size)
    model = FozanGPT(cfg)
    model.eval()

    print(f"Tokenizer  : {tok.vocab_size} token "
          f"({len(tok.special_ids)} spesial + {tok.vocab_size - len(tok.special_ids)} karakter)")
    print(f"Model      : {model.num_params():,} params | {cfg.layers} layer | "
          f"dim {cfg.dim} | {cfg.heads} head (KV {cfg.kv_heads}) | konteks {cfg.block_size}")
    print("-" * 70)

    # 1. tokenizer
    ids = tok.encode("<USER> Halo <END> <ASST> Aku Fozan <END>")
    n_special = sum(1 for i in ids if i in tok.special_ids.values())
    check("marker jadi satu token", n_special == 4
          and len(tok.encode("<USER>")) == 1 and ids[0] == tok.special_ids["<USER>"],
          f"{n_special} token spesial di {len(ids)} token")
    # teks dari dataset percakapan (semua karakternya pasti ada di vocab)
    text = "Halo, Fozan! Ada yang bisa kubantu?"
    check("round-trip teks", tok.decode(tok.encode(text, strict=True)) == text)
    check("karakter asing terdeteksi", tok.unknown_chars("halo 🙂") == ["\U0001f642"])

    # 2. mask — contoh memakai karakter yang pasti ada di vocab (vocab aktif
    #    sekarang tanpa '×' dan '=' dari dataset matematika lama). Jawaban
    #    di-strip oleh encode_example, jadi ekspektasinya juga di-strip
    #    (encode_prompt sudah berakhir dengan satu spasi).
    answer = "Enam belas kali tujuh sama dengan seratus dua belas."
    x, y, m = tok.encode_example("Berapa enam dikali tujuh?", answer)
    answer_ids = tok.encode(answer.strip()) + [tok.end_id]
    masked = [yi for yi, mi in zip(y, m) if mi == 1]
    check("mask = token jawaban saja", masked == answer_ids,
          f"{len(masked)} token jawaban dari {len(x)} total")
    check("mask panjang = input", len(m) == len(x))

    # 3. semua contoh muat
    pairs = load_examples()
    items = encode_examples(pairs, tok, cfg.block_size)
    check("semua contoh dataset muat konteks", len(items) == len(pairs),
          f"{len(items)}/{len(pairs)} contoh, terpanjang {max(it['len'] for it in items)} token")

    # 4. forward + loss + mask
    batch = sample_batch(sort_by_length(items), 4, random.Random(1), tok.pad_id)
    logits, loss = model(*batch[:2], loss_mask=batch[2])
    check("forward + loss + mask", logits.shape == (4, batch[0].shape[1], tok.vocab_size)
          and torch.isfinite(loss), f"logits {tuple(logits.shape)} | loss {loss.item():.4f}")

    # 4b. causal mask: token masa depan tidak boleh mengubah logits masa lalu
    xb = batch[0][:1, :20]
    logits_a, _ = model(xb)
    xb2 = xb.clone()
    xb2[0, -1] = (xb2[0, -1] + 1) % tok.vocab_size
    logits_b, _ = model(xb2)
    diff_past = (logits_a[:, :-1] - logits_b[:, :-1]).abs().max().item()
    diff_last = (logits_a[:, -1] - logits_b[:, -1]).abs().max().item()
    check("causal mask tidak bocor", diff_past < 1e-6 and diff_last > 1e-6,
          f"masa lalu {diff_past:.1e} | token diubah {diff_last:.1e}")

    # 4c. decode seluruh dataset kembali ke teks asli
    bad_rt = [(u[:30], a[:30]) for u, a in pairs
              if tok.decode(tok.encode(u)) != u
              or tok.decode(tok.encode(a)) != a]
    check("round-trip seluruh dataset", not bad_rt,
          f"{len(pairs)} pertanyaan+jawaban" if not bad_rt else repr(bad_rt[:2]))

    # 5. KV-cache == hitung ulang penuh
    idx = torch.tensor([tok.encode_prompt("Halo, Fozan!")])
    logits_prefill, _, kv = model(idx, return_kv=True)
    nxt = logits_prefill[:, -1, :].argmax(dim=-1, keepdim=True)
    logits_cached, _, _ = model(nxt, past=kv, return_kv=True)
    logits_ref, _ = model(torch.cat([idx, nxt], dim=1))
    diff = (logits_cached[:, -1, :] - logits_ref[:, -1, :]).abs().max().item()
    check("KV-cache == hitung ulang penuh", diff < 1e-4, f"selisih maks {diff:.2e}")

    # 6. sliding window
    small = FozanGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=64))
    small.eval()
    out = small.generate(torch.tensor([[tok.special_ids["<USER>"]]]),
                         max_new_tokens=90, temperature=0.9, top_k=5)
    check("fallback sliding window", out.shape[1] > 64, f"{out.shape[1]} token > konteks 64")

    # 6b. generate berhenti di stop token (semua id jadi stop -> 0 token baru)
    prompt = torch.tensor([tok.encode_prompt("Halo")])
    stopped = model.generate(prompt, max_new_tokens=5, temperature=0.9,
                             stop_tokens=range(tok.vocab_size))
    check("generate berhenti di stop token", stopped.shape[1] == prompt.shape[1],
          f"{stopped.shape[1]} token (prompt {prompt.shape[1]})")

    # 7. INT8
    quant = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
    q_out = quant.generate(idx, max_new_tokens=8, temperature=0.9, top_k=5,
                           stop_tokens=(tok.end_id,))
    check("INT8 generate", q_out.shape[1] >= idx.shape[1])

    # 8. kecepatan terukur
    gen = dict(max_new_tokens=48, temperature=0.9, top_k=20)
    t0 = time.time()
    model.generate(idx, **gen)
    t_cache = time.time() - t0
    t0 = time.time()
    cur = idx.clone()
    with torch.inference_mode():
        for _ in range(48):
            logit, _ = model(cur[:, -cfg.block_size:])
            cur = torch.cat([cur, model._sample(logit[:, -1, :], 0.9, 20)], dim=1)
    t_full = time.time() - t0
    print(f"[INFO] 48 token: cache {t_cache:.3f}s vs tanpa-cache {t_full:.3f}s "
          f"-> {t_full / max(t_cache, 1e-9):.1f}x lebih cepat")

    # 8b. langkah training otomatis mengikuti ukuran data
    auto_steps, auto_note = plan_steps(15, 30.0, 0)
    manual_steps, manual_note = plan_steps(15, 30.0, 100)
    check("langkah otomatis dari ukuran data", auto_steps == 450
          and manual_steps == 100 and "manual" in manual_note,
          f"{auto_steps} ({auto_note})")

    # 8c. pretraining memakai urutan token yang sama dengan fine-tuning.
    #     Tanpa spasi ekstra: encode_prompt sudah berakhir dengan SATU spasi
    #     setelah <ASST>, jawaban masuk stripped (perbaikan spasi ganda).
    stream = chat_stream(pairs[:3], tok)
    first = (tok.encode_prompt(pairs[0][0])
             + tok.encode(pairs[0][1].strip()) + [tok.end_id])
    check("pretrain memakai format chat",
          stream.tolist()[:len(first)] == first
          and stream.tolist()[-1] == tok.end_id,
          f"{len(stream)} token untuk 3 contoh")

    # 8c2. batch pretraining HARUS punya bentuk yang sama dengan fine-tuning.
    # Dulu batch_windows() mengembalikan 2 nilai -> run_training crash
    # "not enough values to unpack (expected 3, got 2)".
    pre_batch = batch_windows(stream, 2, 16)
    pre_val = fixed_windows(stream, 16, n=2)
    check("batch pretraining = (x, y, mask)",
          len(pre_batch) == 3 and pre_batch[0].shape == (2, 16)
          and pre_batch[1].shape == (2, 16) and pre_batch[2] is None
          and len(pre_val[0]) == 3
          and all(b[0].shape == b[1].shape == (1, 16) for b in pre_val),
          f"train {tuple(pre_batch[0].shape)}, val {len(pre_val)} window")

    # 8d. satu epoch menyentuh semua contoh tepat sekali
    ep = epoch_batches(sort_by_length(items), 8, random.Random(2), tok.pad_id)
    rows = sum(b[0].shape[0] for b in ep)
    check("epoch_batches mencakup semua contoh", rows == len(items),
          f"{len(ep)} batch, {rows}/{len(items)} contoh")

    # 8e. probe training: held-out, greedy, skor terbaca
    known_q = {q.strip().lower() for q, _ in pairs}
    check("probe tidak ada di dataset",
          all(q.lower() not in known_q for q, _ in PROBES),
          f"{len(PROBES)} probe")
    res = score_probes(model, tok, max_new_tokens=12)
    check("probe menghasilkan skor", res["total"] == len(PROBES)
          and 0.0 <= res["score"] <= 1.0
          and len(res["samples"]) == len(PROBES),
          f"{res['hits']}/{res['total']}")
    greedy = [generate_answer(model, tok, "Siapa kamu?", temperature=0.01,
                              top_k=1, top_p=1.0, max_new_tokens=12)
              for _ in range(2)]
    check("greedy deterministik", greedy[0] == greedy[1], repr(greedy[0][:40]))
    check("finish_answer merapikan output",
          finish_answer("Aku Fozan.  \nSisa") == "Aku Fozan.")

    # 9. checkpoint save/load + ChatEngine (pakai folder sementara, dihapus lagi)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ck.pt"
        save_checkpoint(path, model, tok, best_val=1.0, best_epoch=1)
        _, tok2, meta = load_checkpoint(path)
        check("checkpoint save/load", tok2.itos == tok.itos
              and meta["params"] == model.num_params(),
              f"{path.stat().st_size / 1e6:.2f} MB")
        from fozan.chat import ChatEngine
        engine = ChatEngine(path)
        answer = engine.answer("Halo", max_new_tokens=6)
        leaked = any(m in answer for m in ("<USER>", "<ASST>", "<END>"))
        check("ChatEngine menjawab tanpa marker bocor",
              isinstance(answer, str) and not leaked, repr(answer[:40]))

    # 10. loop training kering: 2 langkah, bobot acak, tanpa hasil training
    with tempfile.TemporaryDirectory() as tmp:
        small = FozanGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=64))
        batch = pad_batch(sort_by_length(items)[:2], tok.pad_id)
        path = Path(tmp) / "dry.pt"
        info = run_training(
            model=small, tokenizer=tok,
            make_epoch_batches=lambda: [batch], val_batches=[batch],
            steps=2, lr=1e-3, out=path, label="[Smoke]",
            warmup_fraction=0.5, ema_decay=0.9, select="final",
            extra={"stage": "smoke"})
        _, _, meta = load_checkpoint(path)
        check("loop training + EMA + jadwal LR",
              meta["selected"] == "final" and meta["steps"] == 2
              and len(meta["val_history"]) == 2
              and info["final_epoch"] == 2,
              f"final val {info['final_val']:.4f}")

    # 10b. jalur pretraining betulan (batch_windows + fixed_windows) bisa
    # dilatih; ini yang dulu crash sebelum sempat menyelesaikan epoch 1.
    with tempfile.TemporaryDirectory() as tmp:
        small = FozanGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=64))
        mini_stream = chat_stream(pairs, tok)
        path = Path(tmp) / "pre.pt"
        run_training(
            model=small, tokenizer=tok,
            make_epoch_batches=lambda: [batch_windows(mini_stream, 2, 32)],
            val_batches=fixed_windows(mini_stream, 32, n=2),
            steps=2, lr=1e-3, out=path, label="[Smoke-pre]",
            warmup_fraction=0.5, ema_decay=0.9, select="final",
            extra={"stage": "smoke-pretrain"})
        _, _, meta = load_checkpoint(path)
        check("loop pretraining (batch_windows) jalan",
              meta["stage"] == "smoke-pretrain" and meta["steps"] == 2,
              f"final val {meta['final_val']:.4f}")

    # 11. pemilihan checkpoint lewat skor probe (probe palsu, tanpa generate)
    with tempfile.TemporaryDirectory() as tmp:
        small = FozanGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=64))
        dry_batch = pad_batch(sort_by_length(items)[:2], tok.pad_id)
        scores = iter([0.1, 0.9, 0.2])

        def fake_probe(_model):
            s = next(scores)
            return {"score": s, "hits": int(s * 10), "total": 10,
                    "leaks": 0, "samples": [("q", "a", True)]}

        path = Path(tmp) / "probe.pt"
        run_training(
            model=small, tokenizer=tok,
            make_epoch_batches=lambda: [dry_batch], val_batches=[dry_batch],
            steps=2, lr=1e-3, out=path, label="[Smoke]",
            warmup_fraction=0.5, ema_decay=0.9, select="probe",
            probe=fake_probe, probe_every_epochs=1,
            extra={"stage": "smoke"})
        _, _, meta = load_checkpoint(path)
        check("pemilihan checkpoint lewat probe",
              meta["selected"] == "probe" and meta["selected_epoch"] == 1
              and meta["probe_score"] == 0.9,
              f"epoch {meta['selected_epoch']} probe {meta['probe_score']:.2f}")

    # 12. DPO loss: saat policy == referensi, margin = 0 -> loss = ln(2).
    #     Itu invarian matematis DPO yang mengecek seluruh jalur logp+mask.
    with tempfile.TemporaryDirectory() as tmp:
        small = FozanGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=64))
        small.eval()
        p, a = pairs[0]
        x, y, m = tok.encode_example(p, a, max_len=64)
        x, y, m = (t.unsqueeze(0) for t in (torch.tensor(x), torch.tensor(y),
                                            torch.tensor(m)))
        with torch.no_grad():
            loss_same, met_same = dpo_loss(small, small, (x, y, m), (x, y, m))
            # policy lain (bobot acak kedua) vs referensi -> margin boleh bukan 0
            other = FozanGPT(ModelConfig(vocab_size=tok.vocab_size, block_size=64))
            other.eval()
            loss_diff, met_diff = dpo_loss(other, small, (x, y, m), (x, y, m))
        check("DPO loss = ln(2) saat policy == referensi",
              abs(loss_same.item() - math.log(2)) < 1e-4
              and 0.0 <= met_same["acc"] <= 1.0
              and torch.isfinite(torch.tensor(loss_diff.item())),
              f"loss_same {loss_same.item():.4f} | loss_diff {loss_diff.item():.4f}")

    # 13. reward rubric: jawaban definisi yang rapi skornya tinggi, jawaban
    #     lepas topik / echo / kosong harus lebih rendah.
    good = score_answer("Apa itu kucing?",
                        "Kucing adalah hewan kecil yang sering dipelihara.")
    off = score_answer("Apa itu kucing?",
                       "Sama-sama. Kalau ada yang bisa kubantu, bilang saja.")
    echo = score_answer("Apa itu kucing?", "apa itu kucing")
    empty = score_answer("Apa itu kucing?", "")
    check("reward rubric membedakan jawaban baik vs buruk",
          good >= 2.5 and off < good and echo < good and empty == 0.0,
          f"baik {good:.1f} | nyasar {off:.1f} | echo {echo:.1f} | kosong {empty:.1f}")

    print("-" * 70)
    print("SEMUA TES LOLOS" if ok else "ADA TES YANG GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
