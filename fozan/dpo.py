"""
fozan/dpo.py — Preference Tuning versi mini (DPO) untuk Fozan.

DPO (Direct Preference Optimization) melatih model dari PASANGAN preferensi
(pertanyaan, jawaban_dipilih, jawaban_ditolak) tanpa reward model dan tanpa
PPO. Loss-nya langsung memperbesar margin log-probability jawaban dipilih
terhadap jawaban ditolak, diukur RELATIF terhadap model referensi (hasil SFT):

  loss = -log sigmoid( beta * [ (logp_chosen - logp_chosen_ref)
                              - (logp_rejected - logp_rejected_ref) ] )

Di lab besar pasangan ini dinilai manusia (RLHF). Di sini pasangan dibangun
OTOMATIS: chosen = jawaban asli dataset, rejected = jawaban contoh LAIN yang
tidak nyambung dengan pertanyaan. Itu persis kegagalan yang terlihat di
evaluasi: jawaban berisi topik lain. Pairing deterministik (seed) supaya
run bisa direproduksi dan dibandingkan.

Catatan skala: model 735K param + 200 pasangan bukan tempat DPO berkilau.
Gunakan LR kecil dan epoch sedikit; tujuannya menggeser preferensi, bukan
menulis ulang model. Checkpoint SFT tidak pernah ditimpa.
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def build_pairs(pairs, seed: int = 1337):
    """(q, a) -> daftar {prompt, chosen, rejected}; rejected = jawaban contoh lain.

    Pairing acak-tapi-deterministik: tiap pertanyaan dipasangkan dengan satu
    jawaban dari contoh lain. Pasangan yang kebetulan identik teksnya
    dibuang (tidak ada sinyal preferensi).
    """
    rng = random.Random(seed)
    n = len(pairs)
    out = []
    for i, (q, a) in enumerate(pairs):
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        rejected = pairs[j][1]
        if not q.strip() or rejected.strip() == a.strip():
            continue
        out.append({"prompt": q, "chosen": a, "rejected": rejected})
    return out


def sequence_logp(model, x, y, mask) -> torch.Tensor:
    """Jumlah log-prob token jawaban per baris -> (B,).

    Mask (1 di token jawaban, 0 di prompt & padding) memastikan hanya token
    yang dilatih SFT ikut dihitung — objective preference di ruang yang sama
    dengan objective SFT.
    """
    logits, _ = model(x)
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask.float()).sum(-1)


def dpo_loss(policy, ref, chosen, rejected, beta: float = 0.1):
    """chosen/rejected: tuple (x, y, mask) yang sudah di-pad per kumpulannya.

    Mengembalikan (loss, metrik). `acc` = fraksi pasangan yang marginnya
    sudah positif; naik ke ~1.0 lebih cepat dari loss turun.
    """
    pc = sequence_logp(policy, *chosen)
    pr = sequence_logp(policy, *rejected)
    with torch.no_grad():
        rc = sequence_logp(ref, *chosen)
        rr = sequence_logp(ref, *rejected)
    margin = beta * ((pc - rc) - (pr - rr))
    loss = -F.logsigmoid(margin).mean()
    metrics = {
        "acc": float((margin > 0).float().mean()),
        "margin": float(margin.mean().detach()),
        "logp_chosen": float(pc.mean().detach()),
        "logp_rejected": float(pr.mean().detach()),
    }
    return loss, metrics
