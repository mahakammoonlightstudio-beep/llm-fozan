"""
fozan/model.py — FozanGPT: decoder transformer kecil yang dirancang untuk CPU.

Arsitektur ini dibawa utuh dari v2 (sudah terbukti stabil di lr 1e-3 pada
CPU i3-1215U tanpa spike loss); yang berubah di v3 hanyalah vocab-nya —
sekarang subword BPE, bukan char-level.

Semua pilihan arsitektur punya alasan terukur, bukan tren:

  RoPE          positional encoding bawaan di rotasi q/k -> 0 parameter posisi,
                tidak ada tabel yang harus dicocokkan ke block_size.
  GQA           4 query head memakai 2 KV head -> proyeksi KV & KV-cache
                separuh, decode lebih cepat, kualitas hampir sama.
  SwiGLU        gate * up lalu down, 8/3 x dim -> kualitas per parameter lebih
                baik daripada MLP GELU 4x pada budget param yang sama.
  RMSNorm       tanpa mean/bias -> lebih murah dari LayerNorm.
  QK-norm       q dan k dinormalisasi per head sebelum RoPE -> training stabil
                di lr 1e-3 tanpa loss meledak.
  Zero-scale    proyeksi residual di-init lebih kecil -> tidak ada spike awal.
  Weight tying  embedding input = output head -> vocab besar hemat banyak param.
  Tanpa bias    semua Linear bias=False -> lebih sedikit param, lebih cache-friendly.
  SDPA          F.scaled_dot_product_attention (kernel fused PyTorch).
  KV-cache      generate tidak menghitung ulang konteks tiap token.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


# --------------------------------------------------------------------------- #
# blok dasar
# --------------------------------------------------------------------------- #
_HAS_FUSED_RMS = hasattr(F, "rms_norm")


class RMSNorm(nn.Module):
    """RMSNorm. Pakai kernel fused F.rms_norm kalau tersedia.

    Versi manual (`x.pow(2).mean(-1)`) menghasilkan 3 tensor elementwise per
    panggilan; kernel fused memotongnya jadi satu panggilan.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        if _HAS_FUSED_RMS:
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_tables(block_size: int, head_dim: int, base: float = 10_000.0):
    """cos/sin (block_size, head_dim) siap dipakai rotasi gaya GPT-NeoX."""
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    freqs = torch.outer(torch.arange(block_size, dtype=torch.float32), inv)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos, sin


def apply_rope(x, cos, sin):
    """x: (B, H, T, head_dim); cos/sin: (1, 1, T, head_dim). Rotasi rotate-half.

    addcmul = satu kernel fused untuk `x*cos + rot*sin`, bukan dua tahap.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return torch.addcmul(x * cos, rotated, sin)


class Block(nn.Module):
    """pre-norm: RMSNorm -> GQA+RoPE+QK-norm -> residual, RMSNorm -> SwiGLU -> residual."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dim, heads, kv_heads = cfg.dim, cfg.heads, cfg.kv_heads
        self.heads, self.kv_heads = heads, kv_heads
        self.head_dim = cfg.head_dim
        self.rep = heads // kv_heads
        self.dropout = cfg.dropout

        self.ln1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, (heads + 2 * kv_heads) * self.head_dim, bias=False)
        # satu normalisasi bersama untuk q dan k: secara matematis sama dengan
        # q_norm/k_norm terpisah yang bobotnya di-tie, tapi satu kernel bukan dua
        self.qk_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.ln2 = RMSNorm(dim)
        self.w1 = nn.Linear(dim, cfg.hidden_dim, bias=False)   # gate
        self.w3 = nn.Linear(dim, cfg.hidden_dim, bias=False)   # up
        self.w2 = nn.Linear(cfg.hidden_dim, dim, bias=False)   # down

    def forward(self, x, cos, sin, past=None, causal=True):
        B, T, C = x.shape
        h = self.ln1(x)

        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        q, k, v = self.qkv(h).split([q_dim, kv_dim, kv_dim], dim=-1)

        # QK-norm dalam SATU panggilan: 1 kernel untuk q dan k sekaligus.
        # Dilakukan sebelum transpose supaya input masih contiguous.
        qk = torch.cat([q.view(B, T, self.heads, self.head_dim),
                        k.view(B, T, self.kv_heads, self.head_dim)], dim=2)
        qk = self.qk_norm(qk).transpose(1, 2)   # (B, heads+kv_heads, T, head_dim)
        q, k = qk[:, :self.heads], qk[:, self.heads:]
        v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # KV-cache menyimpan versi belum-diulang (separuh memori -> inti GQA)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        kv = (k, v)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(y)

        g = self.ln2(x)
        x = x + self.w2(F.silu(self.w1(g)) * self.w3(g))
        return x, kv


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class FozanGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.ln_f = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying

        cos, sin = rope_tables(cfg.block_size, cfg.head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init)
        # proyeksi residual di-scale menurut kedalaman (GPT-2 paper)
        scale = 0.02 / math.sqrt(2 * cfg.layers)
        for blk in self.blocks:
            nn.init.normal_(blk.proj.weight, std=scale)
            nn.init.normal_(blk.w2.weight, std=scale)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    # ---------------- forward ----------------
    def forward(self, idx, targets=None, loss_mask=None, past=None, return_kv=False):
        """past hanya untuk decode SATU token per langkah (kontrak generate).

        Dengan past, perhatian dipakai bebas (is_causal=False) karena benar
        hanya untuk T=1: token baru boleh melihat seluruh cache. Untuk blok
        T>1 setelah past, causal dengan offset tidak bisa diekspresikan
        is_causal=True — jangan gunakan jalur itu (lihat tests/smoke_test.py).
        """
        B, T = idx.shape
        pos0 = 0 if past is None else past[0][0].shape[2]
        if pos0 + T > self.cfg.block_size:
            raise ValueError(
                f"panjang {pos0 + T} melebihi konteks {self.cfg.block_size}")
        cos = self.rope_cos[pos0:pos0 + T].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[pos0:pos0 + T].unsqueeze(0).unsqueeze(0)

        x = self.drop(self.tok(idx))
        kvs, causal = [], past is None  # prefill: causal; decode 1 token: bebas mask
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin,
                        past=(past[i] if past is not None else None),
                        causal=causal)
            kvs.append(kv)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size),
                                 targets.reshape(-1), reduction="none")
            if loss_mask is not None:
                m = loss_mask.reshape(-1).float()
                loss = (ce * m).sum() / m.sum().clamp(min=1.0)
            else:
                loss = ce.mean()
        if return_kv:
            return logits, loss, kvs
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    # ---------------- sampling ----------------
    @staticmethod
    def _sample(logits, temperature=0.8, top_k=None, top_p=None,
                previous=None, repetition_penalty=1.0):
        logits = logits.float()
        if repetition_penalty and repetition_penalty != 1.0 and previous:
            ids = torch.tensor(sorted(set(previous)), dtype=torch.long,
                               device=logits.device)
            sel = logits.index_select(1, ids)
            sel = torch.where(sel < 0, sel * repetition_penalty,
                              sel / repetition_penalty)
            logits = logits.scatter(1, ids.unsqueeze(0).expand(logits.size(0), -1), sel)
        logits = logits / max(temperature, 1e-5)
        if top_k:
            kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][:, -1:]
            logits = logits.masked_fill(logits < kth, -float("inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            drop = probs - F.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits = sorted_logits.masked_fill(drop, -float("inf"))
            logits = torch.full_like(logits, -float("inf")).scatter(1, order, sorted_logits)
        return torch.multinomial(F.softmax(logits, dim=-1), 1)

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens=200, temperature=0.8, top_k=None,
                 top_p=None, repetition_penalty=1.0, stop_tokens=()):
        """Sampling token demi token dengan KV-cache + sliding window."""
        stop = {int(t) for t in stop_tokens}
        generated = []
        logits, _, kv = self.forward(idx, return_kv=True)

        for step in range(max_new_tokens):
            nxt = self._sample(logits[:, -1, :], temperature, top_k, top_p,
                               generated, repetition_penalty)
            tid = int(nxt.item())
            if tid in stop:
                break
            idx = torch.cat([idx, nxt], dim=1)
            generated.append(tid)
            if step == max_new_tokens - 1:
                break
            pos0 = kv[0][0].shape[2]
            if pos0 + 1 > self.cfg.block_size:
                # konteks penuh: hitung ulang jendela terakhir
                logits, _, kv = self.forward(idx[:, -self.cfg.block_size:],
                                             return_kv=True)
            else:
                logits, _, kv = self.forward(nxt, past=kv, return_kv=True)
        return idx
