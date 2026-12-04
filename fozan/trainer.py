"""
fozan/trainer.py (v3) — mesin training bersama untuk pretrain.py & finetune.py.

Struktur di sini yang menentukan kualitas hasil (pelajaran v1 & v2):

  * Yang disimpan = bobot EMA di AKHIR jadwal LR, bukan langkah dengan val
    terbaik. Di data sekecil ini val loss naik sejak epoch pertama begitu
    model mulai menghafal; memilih val terbaik berarti menyimpan model yang
    baru 3 epoch dilatih — persis bug yang merusak v1.
  * Validasi memakai SEMUA batch validasi (bukan sampel acak berulang),
    jadi angkanya deterministik dan bisa dibandingkan antar epoch.
  * LR: warmup lalu cosine turun ke ~0. Langkah terakhir = bobot paling
    matang. Catatan terukur: finetune butuh peak LR 1e-3 (arsitektur stabil
    di lr itu); 2e-4 membuat train loss mentok ~0.42.
  * EMA (exponential moving average) meratakan noise AdamW/dropout sebelum
    validasi dan checkpoint.
  * Probe generasi (held-out, greedy) dijalankan berkala; dengan
    select="probe" checkpoint dipilih dari kualitas jawaban, bukan dari
    val loss yang cuma mengukur kecocokan token.
  * Log per epoch berisi rata-rata train loss epoch itu, bukan satu batch.
  * Weight decay tidak dikenakan ke norm/bias/embedding (praktik standar).
  * Semua info penting ikut tersimpan di checkpoint (arch, config, vocab
    BPE lengkap, riwayat per epoch).
"""
from __future__ import annotations

import copy
import os
import time
from pathlib import Path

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


def resolve_device(requested: str = "auto") -> torch.device:
    """auto -> CUDA kalau ada, kalau tidak CPU. Tolak CUDA yang tidak ada."""
    if requested in (None, "", "auto"):
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA diminta tetapi tidak tersedia. Pakai --device cpu "
                "atau jalankan di mesin/Kaggle dengan GPU.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(
                f"GPU {device.index} tidak ada; tersedia {torch.cuda.device_count()} GPU.")
    return device


def setup_distributed(device_requested: str = "auto", require: bool = False):
    """Siapkan DDP dari environment torchrun -> (device, rank, world, aktif).

    Tanpa torchrun (WORLD_SIZE <= 1) fungsi ini menjadi no-op dan memakai
    resolve_device biasa. `require=True` dipakai flag --ddp supaya kesalahan
    "lupa torchrun" langsung terlihat, bukan diam-diam training single GPU.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if world_size <= 1:
        if require:
            raise SystemExit(
                "--ddp butuh torchrun. Contoh:\n"
                "  torchrun --standalone --nproc_per_node=2 "
                "scripts/finetune.py --ddp --device cuda --amp")
        return resolve_device(device_requested), 0, 1, False
    if not torch.distributed.is_available():
        raise SystemExit("torch.distributed tidak tersedia di instalasi PyTorch ini.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available() and device_requested != "cpu"
    backend = "nccl" if use_cuda else "gloo"
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    # Kaggle/Linux memakai env:// (torchrun). FileStore tersedia sebagai
    # override untuk mesin yang TCPStore-nya tidak didukung (mis. Windows
    # tanpa libuv): set FOZAN_DDP_INIT=file:///path/ke/init.
    init_method = os.environ.get("FOZAN_DDP_INIT", "env://")
    rank = int(os.environ.get("RANK", "0"))
    if init_method == "env://":
        torch.distributed.init_process_group(backend=backend)
    else:
        torch.distributed.init_process_group(
            backend=backend, init_method=init_method,
            rank=rank, world_size=world_size)
    return device, torch.distributed.get_rank(), world_size, True


def wrap_ddp(model, device):
    """Bungkus model kalau process group aktif; model asli tetap bisa di-unwrap."""
    if not distributed_active():
        return model
    if device.type == "cuda":
        return torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index])
    return torch.nn.parallel.DistributedDataParallel(model)


def cleanup_distributed() -> None:
    if distributed_active():
        torch.distributed.destroy_process_group()


def shard_batches(batches, rank: int, world_size: int):
    """Bagi batch per rank dengan jumlah SAMA supaya DDP tidak menggantung.

    Sisa batch yang tidak habis dibagi world_size dibuang (paling banyak
    world_size-1 batch per epoch); ini jauh lebih aman daripada satu rank
    kehabisan batch lalu menunggu di barrier.
    """
    if world_size <= 1:
        return batches
    usable = len(batches) - (len(batches) % world_size)
    return batches[rank:usable:world_size]


def distributed_active() -> bool:
    """True kalau proses ini bagian dari process group yang sudah di-init."""
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def is_main_process() -> bool:
    return not distributed_active() or torch.distributed.get_rank() == 0


def distributed_barrier() -> None:
    if distributed_active():
        torch.distributed.barrier()


def unwrap(model):
    """Kembalikan model asli dari DistributedDataParallel/DataParallel."""
    return model.module if hasattr(model, "module") else model


def move_batch(batch, device):
    """Pindahkan (x, y, mask) ke device; mask boleh None."""
    x, y, mask = batch
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    if mask is not None:
        mask = mask.to(device, non_blocking=True)
    return x, y, mask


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
    """Warmup singkat lalu cosine ke ~0 (final LR = max_lr/1000)."""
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
def evaluate_batches(model, batches, device=None) -> float:
    """Rata-rata loss di SEMUA batch validasi (deterministik)."""
    if not batches:
        raise ValueError("tidak ada batch validasi")
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    total = 0.0
    for batch in batches:
        x, y, mask = move_batch(batch, device)
        _, loss = model(x, y, loss_mask=mask)
        total += float(loss)
    if was_training:
        model.train()
    return total / len(batches)


class WeightEMA:
    """Salinan bobot yang bergerak lambat: w_ema = d*w_ema + (1-d)*w."""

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
    """Salinan bobot di CPU: aman disimpan walau training berjalan di GPU."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path, model: FozanGPT, tokenizer: Tokenizer, **extra):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": ARCH,
        "config": model.cfg.to_dict(),
        "model_state": snapshot(model),
        "vocab": tokenizer.payload(),   # vocab BPE lengkap: itos, stoi, merges
        "params": model.num_params(),
    }
    payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(path, device="cpu"):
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
        name = ckpt.get("arch", "format lama")
        msg = (f"{path} dibuat oleh arsitektur {name}, bukan {ARCH}.\n"
               f"Checkpoint lama tidak kompatibel (tokenizer & vocab berbeda).")
        raise SystemExit(msg + "\nLatih ulang dari scripts/pretrain.py.")
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = FozanGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(torch.device(device))
    model.eval()
    return model, Tokenizer.from_payload(ckpt["vocab"]), ckpt


# --------------------------------------------------------------------------- #
# loop training
# --------------------------------------------------------------------------- #
def run_training(*, model, tokenizer, make_epoch_batches, val_batches,
                 steps, lr, out, label,
                 weight_decay=0.1, eval_every_epochs=1, patience_epochs=0,
                 grad_clip=1.0, ema_decay=0.99, select="final",
                 probe=None, probe_every_epochs=8,
                 warmup_fraction=0.08, target_loss=0.0, extra=None,
                 device="cpu", amp=False, epoch_dir=None):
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

    device="cuda" memindahkan model & batch ke GPU; amp=True mengaktifkan
    autocast fp16 + GradScaler (hanya berarti di CUDA, mis. T4).

    epoch_dir: kalau diisi, simpan checkpoint EMA setiap epoch ke folder itu
    (hanya rank 0). Dipakai untuk membandingkan epoch awal vs akhir sebelum
    memilih checkpoint rilis.

    Kalau model dibungkus DistributedDataParallel, EMA/evaluasi/probe/save
    memakai model asli (tanpa prefix "module.") dan hanya rank 0 yang menulis
    checkpoint. make_epoch_batches() milik pemanggil yang membagi batch per
    rank; fungsi ini hanya menjaga semua rank tetap sinkron.
    """
    device = torch.device(device)
    model.to(device)
    raw_model = unwrap(model)
    main = is_main_process()
    log = print if main else (lambda *a, **k: None)
    use_amp = bool(amp) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # PyTorch < 2.4
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    log(f"{label} device: {device}"
        f"{' | autocast fp16' if use_amp else ''}"
        f"{' | DDP rank ' + str(torch.distributed.get_rank()) if distributed_active() else ''}")
    if epoch_dir is not None and main:
        log(f"{label} checkpoint per epoch -> {epoch_dir}")

    eval_every_epochs = max(1, int(eval_every_epochs))  # 0 -> ZeroDivisionError
    opt = build_optimizer(model, lr, weight_decay)
    sched = build_scheduler(opt, steps, warmup_fraction)
    ema = WeightEMA(raw_model, ema_decay)

    # titik awal ikut diukur: kalau training justru memburuk, --select best
    # bisa kembali ke bobot sebelum training (mis. checkpoint pretraining).
    val0 = evaluate_batches(ema.model, val_batches, device)
    log(f"{label} val awal (sebelum training): {val0:.4f}")
    best = {"val": val0, "epoch": 0, "state": snapshot(ema.model)}
    probe_best = {"score": -1.0, "epoch": 0, "state": None}
    probe_history = []
    if probe is not None and main:
        base = probe(ema.model)
        probe_best.update(score=base["score"], epoch=0,
                          state=snapshot(ema.model))
        log(f"{label} probe awal: {base['hits']}/{base['total']} "
            f"({base['score'] * 100:.0f}%) | {_probe_line(base)}")
    distributed_barrier()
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
        for batch in batches:
            if step >= steps:
                break
            x, y, mask = move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=use_amp):
                _, loss = model(x, y, loss_mask=mask)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
            sched.step()
            ema.update(raw_model)
            step += 1
            total += float(loss.detach())
            n += 1

        if epoch % eval_every_epochs and step < steps:
            continue

        val = evaluate_batches(ema.model, val_batches, device)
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
        log(f"{label} epoch {epoch:3d} | step {step:5d}/{steps} | "
            f"train {train_avg:.4f} | val {val:.4f}{mark} | "
            f"{speed:.1f} steps/s | ETA {eta:.0f}s")

        epoch_probe = None
        if probe is not None and main and probe_every_epochs > 0 and (
                epoch % probe_every_epochs == 0 or step >= steps):
            res = probe(ema.model)
            epoch_probe = res["score"]
            probe_history.append((epoch, round(res["score"], 3),
                                  res["hits"], res["total"]))
            log(f"{label} probe {epoch:3d} | {res['hits']}/{res['total']} "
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

        if main and epoch_dir is not None:
            epoch_extra = dict(extra or {})
            epoch_extra.update(epoch=epoch, val=val, steps=step,
                               probe_score=epoch_probe)
            save_checkpoint(
                Path(epoch_dir) / f"{Path(out).stem}_epoch{epoch:03d}.pt",
                ema.model, tokenizer, **epoch_extra)
        distributed_barrier()

        if target_loss and val <= target_loss:
            stopped = f"target val <= {target_loss} tercapai di epoch {epoch}"
            break
        if patience_epochs and bad >= patience_epochs:
            stopped = (f"val tidak membaik {patience_epochs} epoch berturut-turut "
                       f"(berhenti di epoch {epoch})")
            break

    # bobot yang dipakai: EMA final / val terbaik / skor probe terbaik
    if main:
        if probe is not None and select == "probe" and probe_best["epoch"] > 0:
            raw_model.load_state_dict(probe_best["state"])
            chosen, chosen_epoch = "probe", probe_best["epoch"]
            chosen_val = next((h[2] for h in history if h[0] == chosen_epoch),
                              last_val)
        elif select == "best" and best["state"] is not None:
            raw_model.load_state_dict(best["state"])
            chosen, chosen_epoch, chosen_val = "best", best["epoch"], best["val"]
        else:
            raw_model.load_state_dict(ema.model.state_dict())
            chosen, chosen_epoch, chosen_val = "final", epoch, last_val

        save_checkpoint(
            out, raw_model, tokenizer,
            best_val=best["val"], best_epoch=best["epoch"],
            final_val=last_val, final_epoch=epoch,
            selected=chosen, selected_epoch=chosen_epoch, selected_val=chosen_val,
            steps=step, val_history=history, ema_decay=ema_decay,
            probe_score=probe_best["score"] if probe is not None else None,
            probe_epoch=probe_best["epoch"] if probe is not None else None,
            probe_history=probe_history,
            stopped_reason=stopped, **(extra or {}))
    else:
        chosen, chosen_epoch, chosen_val = "final", epoch, last_val

    distributed_barrier()
    elapsed = time.time() - t0
    log(f"\n{label} selesai {elapsed:.1f}s -> {out}")
    extra_bits = ""
    if probe is not None and chosen == "probe":
        extra_bits = (f", probe {probe_best['score'] * 100:.0f}%")
    log(f"{label} disimpan: EMA {chosen} epoch {chosen_epoch} "
        f"(val {chosen_val:.4f}{extra_bits})")
    if chosen == "final" and best["epoch"] not in (0, epoch):
        log(f"{label} val terbaik saat training: epoch {best['epoch']} "
            f"(val {best['val']:.4f}) — sengaja tidak dipakai: di data "
            f"sekecil ini val naik karena hafalan, bukan karena model "
            f"memburuk.")
    if stopped:
        log(f"{label} berhenti: {stopped}")
    return {"best_val": best["val"], "best_epoch": best["epoch"],
            "final_val": last_val, "final_epoch": epoch,
            "selected": chosen, "steps": step}
