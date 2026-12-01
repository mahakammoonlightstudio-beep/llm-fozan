"""
fozan/trainer.py — mesin training bersama untuk pretrain.py & finetune.py.

Struktur di sini yang menentukan kualitas hasil:

  * Yang disimpan = bobot EMA di AKHIR jadwal LR, bukan langkah dengan val
    terbaik. Di data 186 contoh, val loss (22 contoh) naik sejak epoch
    pertama begitu model mulai menghafal; memilih val terbaik berarti
    menyimpan model yang baru 3 epoch dilatih. Itu persis yang terjadi di
    log v2: berhenti di step 63 dari 630, dan jawabannya ngawur.
  * Validasi memakai SEMUA batch validasi (bukan 8 sampel acak berulang),
    jadi angkanya deterministik dan bisa dibandingkan antar epoch.
  * LR: warmup lalu cosine turun ke ~0. Langkah terakhir = bobot paling
    matang, bukan potongan di tengah LR tinggi. Catatan terukur: finetune
    butuh peak LR 1e-3 (arsitektur memang dirancang stabil di lr itu);
    2e-4 membuat train loss mentok ~0.42 dan hafalan evaluasi rendah.
  * EMA (exponential moving average) meratakan noise AdamW/dropout sebelum
    validasi dan checkpoint.
  * Probe generasi (held-out, greedy) dijalankan berkala; dengan
    `select="probe"` checkpoint dipilih dari kualitas jawaban, bukan dari
    val loss yang cuma mengukur kecocokan token.
  * Log per epoch berisi rata-rata train loss epoch itu, bukan satu batch.
  * weight decay tidak dikenakan ke norm/bias/embedding (praktik standar).
  * semua info penting ikut tersimpan di checkpoint (arch, config, val,
    riwayat per epoch), sehingga evaluate.py/chat.py tidak bisa salah
    membangun model.
"""
from __future__ import annotations

import copy
import os
import time

import torch

from .config import ARCH, ModelConfig
from .model import FozanGPT
from .tokenizer import Tokenizer


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def pick_threads(requested: int = 0) -> int:
    """Default: semua core kecuali satu (biar UI/OS tetap responsif)."""
    if requested and requested > 0:
        return requested
    return max(1, (os.cpu_count() or 2) - 1)


def configure_threads(requested: int = 0) -> int:
    n = pick_threads(requested)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)  # hindari oversubscription di CPU kecil
    except RuntimeError:
        pass  # sudah diset di proses ini
    return torch.get_num_threads()


# --------------------------------------------------------------------------- #
# optimizer
# --------------------------------------------------------------------------- #
def build_optimizer(model, lr: float, weight_decay: float = 0.1):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def plan_steps(units_per_epoch: int, epochs: float, steps: int = 0):
    """Jumlah langkah training: manual (--steps) atau otomatis dari data.

    Otomatis = `epochs` x berapa langkah yang setara satu putaran penuh data.
    Jadi saat dataset ditambah, jumlah langkah ikut naik tanpa perlu ditebak.
    """
    if steps > 0:
        return steps, "manual (--steps)"
    per_epoch = max(1, int(units_per_epoch))
    total = max(20, round(epochs * per_epoch))
    return total, f"otomatis = {epochs:g} epoch x {per_epoch} langkah/epoch"


def build_scheduler(opt, steps: int, warmup_fraction: float = 0.08):
    """Warmup singkat lalu cosine ke ~0 (final LR = max_lr/1000).

    OneCycle butuh minimal 4 langkah (fase warmup >= 2); untuk run super
    pendek (mis. uji asap 2 langkah) dipakai LR tetap supaya tidak error.
    """
    if steps < 4:
        return torch.optim.lr_scheduler.ConstantLR(
            opt, factor=1.0, total_iters=max(1, steps))
    return torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=opt.param_groups[0]["lr"], total_steps=steps,
        pct_start=min(max(warmup_fraction, 0.01), 0.5), anneal_strategy="cos",
        div_factor=10.0, final_div_factor=100.0)


# --------------------------------------------------------------------------- #
# evaluasi, EMA & checkpoint
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def _probe_line(res) -> str:
    """Contoh jawaban probe yang paling informatif (yang gagal lebih dulu)."""
    samples = res.get("samples") or []
    if not samples:
        return ""
    question, answer, _ = next((s for s in samples if not s[2]), samples[0])
    return f'"{question}" -> "{answer[:60]}"'


@torch.inference_mode()
def evaluate_batches(model, batches) -> float:
    """Rata-rata loss di SEMUA batch validasi (deterministik)."""
    if not batches:
        raise ValueError("tidak ada batch validasi")
    was_training = model.training
    model.eval()
    total = 0.0
    for x, y, mask in batches:
        _, loss = model(x, y, loss_mask=mask)
        total += float(loss)
    if was_training:
        model.train()
    return total / len(batches)


class WeightEMA:
    """Salinan bobot yang bergerak lambat: w_ema = d*w_ema + (1-d)*w.

    Dengan decay 0.99, bobot untuk evaluasi/checkpoint adalah rata-rata
    ~100 langkah terakhir — cukup untuk menghapus noise AdamW dan dropout
    tanpa tertinggal dari jadwal LR.
    """

    def __init__(self, model, decay: float = 0.99):
        self.decay = decay
        self.model = copy.deepcopy(model)
        self.model.eval()

    @torch.no_grad()
    def update(self, source):
        d = self.decay
        for ema_p, p in zip(self.model.parameters(), source.parameters()):
            ema_p.mul_(d).add_(p, alpha=1.0 - d)


def snapshot(model):
    return copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()})


def save_checkpoint(path, model: FozanGPT, tokenizer: Tokenizer, **extra):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": ARCH,
        "config": model.cfg.to_dict(),
        "model_state": model.state_dict(),
        "itos": tokenizer.itos,
        "stoi": tokenizer.stoi,
        "special": tokenizer.special_ids,
        "params": model.num_params(),
    }
    payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(path):
    """-> (model, tokenizer, ckpt). Pesan jelas kalau checkpoint format lama."""
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"Checkpoint tidak ditemukan: {path}\n"
            f"Latih dulu: python scripts/prepare.py && python scripts/pretrain.py "
            f"&& python scripts/finetune.py")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != ARCH:
        raise SystemExit(
            f"{path} dibuat oleh arsitektur lama ({ckpt.get('arch', 'fozan-mini-v1')}), "
            f"sekarang modelnya {ARCH} (RoPE + GQA + SwiGLU).\n"
            f"Checkpoint lama tidak bisa dimuat — latih ulang dengan pipeline baru.")
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = FozanGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, Tokenizer(ckpt["itos"], ckpt["stoi"]), ckpt


# --------------------------------------------------------------------------- #
# loop training
# --------------------------------------------------------------------------- #
def run_training(*, model, tokenizer, make_epoch_batches, val_batches,
                 steps, lr, out, label,
                 weight_decay=0.1, eval_every_epochs=1, patience_epochs=0,
                 grad_clip=1.0, ema_decay=0.99, select="final",
                 probe=None, probe_every_epochs=8,
                 warmup_fraction=0.08, target_loss=0.0, extra=None):
    """Loop training: epoch penuh, EMA, validasi deterministik.

    make_epoch_batches() -> daftar batch untuk satu epoch (dipanggil tiap
                            epoch; urutannya boleh diacak ulang).
    val_batches          -> daftar batch validasi TETAP, dievaluasi semua.

    select="final" (default): simpan EMA di akhir jadwal LR.
    select="best"           : simpan EMA dengan val terbaik.
    select="probe"          : simpan EMA dengan skor probe terbaik
                              (fallback ke final kalau probe tidak pernah
                              membaik dari kondisi awal).

    probe(model) -> dict berisi score/hits/total/samples (lihat
    fozan/probes.py). Dipanggil sebelum training dan tiap
    `probe_every_epochs` epoch.
    """
    eval_every_epochs = max(1, int(eval_every_epochs))  # 0 -> ZeroDivisionError
    opt = build_optimizer(model, lr, weight_decay)
    sched = build_scheduler(opt, steps, warmup_fraction)
    ema = WeightEMA(model, ema_decay)

    # titik awal ikut diukur: kalau training justru memburuk, --select best
    # bisa kembali ke bobot sebelum training (mis. checkpoint pretraining).
    val0 = evaluate_batches(ema.model, val_batches)
    print(f"{label} val awal (sebelum training): {val0:.4f}")
    best = {"val": val0, "epoch": 0, "state": snapshot(ema.model)}
    probe_best = {"score": -1.0, "epoch": 0, "state": None}
    probe_history = []
    if probe is not None:
        base = probe(ema.model)
        probe_best.update(score=base["score"], epoch=0,
                          state=snapshot(ema.model))
        print(f"{label} probe awal: {base['hits']}/{base['total']} "
              f"({base['score'] * 100:.0f}%) | {_probe_line(base)}")
    history, bad, stopped = [], 0, ""
    last_val, step, epoch = float("inf"), 0, 0
    model.train()
    t0 = time.time()

    while step < steps:
        epoch += 1
        batches = make_epoch_batches()
        if not batches:
            raise ValueError("make_epoch_batches() mengembalikan daftar kosong")
        total, n = 0.0, 0
        for x, y, mask in batches:
            if step >= steps:
                break
            _, loss = model(x, y, loss_mask=mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            ema.update(model)
            step += 1
            total += float(loss.detach())
            n += 1

        if epoch % eval_every_epochs and step < steps:
            continue

        val = evaluate_batches(ema.model, val_batches)
        last_val = val
        train_avg = total / max(n, 1)
        history.append((epoch, round(train_avg, 4), round(val, 4)))
        speed = step / max(time.time() - t0, 1e-9)
        eta = (steps - step) / speed
        mark = ""
        if val < best["val"] - 1e-4:
            best.update(val=val, epoch=epoch, state=snapshot(ema.model))
            bad, mark = 0, "  *best"
        else:
            bad += 1
        print(f"{label} epoch {epoch:3d} | step {step:5d}/{steps} | "
              f"train {train_avg:.4f} | val {val:.4f}{mark} | "
              f"{speed:.1f} steps/s | ETA {eta:.0f}s")

        if probe is not None and probe_every_epochs > 0 and (
                epoch % probe_every_epochs == 0 or step >= steps):
            res = probe(ema.model)
            probe_history.append((epoch, round(res["score"], 3),
                                  res["hits"], res["total"]))
            print(f"{label} probe {epoch:3d} | {res['hits']}/{res['total']} "
                  f"({res['score'] * 100:.0f}%) | {_probe_line(res)}")
            # Naikkan hanya kalau skor benar-benar membaik. Kalau seri,
            # ambil epoch yang lebih matang — TAPI jangan biarkan skor yang
            # seri dengan bobot awal (epoch 0) menggantikannya; kalau itu
            # terjadi, "fallback ke final" tidak pernah jalan.
            if (res["score"] > probe_best["score"]
                    or (res["score"] == probe_best["score"]
                        and probe_best["epoch"] > 0)):
                probe_best.update(score=res["score"], epoch=epoch,
                                  state=snapshot(ema.model))

        if target_loss and val <= target_loss:
            stopped = f"target val <= {target_loss} tercapai di epoch {epoch}"
            break
        if patience_epochs and bad >= patience_epochs:
            stopped = (f"val tidak membaik {patience_epochs} epoch berturut-turut "
                       f"(berhenti di epoch {epoch})")
            break

    # bobot yang dipakai: EMA final / val terbaik / skor probe terbaik
    if probe is not None and select == "probe" and probe_best["epoch"] > 0:
        model.load_state_dict(probe_best["state"])
        chosen, chosen_epoch = "probe", probe_best["epoch"]
        chosen_val = next((h[2] for h in history if h[0] == chosen_epoch),
                          last_val)
    elif select == "best" and best["state"] is not None:
        model.load_state_dict(best["state"])
        chosen, chosen_epoch, chosen_val = "best", best["epoch"], best["val"]
    else:
        model.load_state_dict(ema.model.state_dict())
        chosen, chosen_epoch, chosen_val = "final", epoch, last_val

    save_checkpoint(
        out, model, tokenizer,
        best_val=best["val"], best_epoch=best["epoch"],
        final_val=last_val, final_epoch=epoch,
        selected=chosen, selected_epoch=chosen_epoch, selected_val=chosen_val,
        steps=step, val_history=history, ema_decay=ema_decay,
        probe_score=probe_best["score"] if probe is not None else None,
        probe_epoch=probe_best["epoch"] if probe is not None else None,
        probe_history=probe_history,
        stopped_reason=stopped, **(extra or {}))

    elapsed = time.time() - t0
    print(f"\n{label} selesai {elapsed:.1f}s -> {out}")
    extra_bits = ""
    if probe is not None and chosen == "probe":
        extra_bits = (f", probe {probe_best['score'] * 100:.0f}%")
    print(f"{label} disimpan: EMA {chosen} epoch {chosen_epoch} "
          f"(val {chosen_val:.4f}{extra_bits})")
    if chosen == "final" and best["epoch"] not in (0, epoch):
        print(f"{label} val terbaik saat training: epoch {best['epoch']} "
              f"(val {best['val']:.4f}) — sengaja tidak dipakai: di data "
              f"sekecil ini val naik karena hafalan, bukan karena model "
              f"memburuk.")
    if stopped:
        print(f"{label} berhenti: {stopped}")
    return {"best_val": best["val"], "best_epoch": best["epoch"],
            "final_val": last_val, "final_epoch": epoch,
            "selected": chosen, "steps": step}
