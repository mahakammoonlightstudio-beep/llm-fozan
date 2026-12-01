"""
model.py — FozanMini: GPT-style decoder transformer kecil untuk CPU.

Konfigurasi default (~1.1 juta parameter):
  vocab ~80-an char-level, 4 layer, 4 head, dim 128, context 192-256 char.
Cukup cepat dilatih di i3-1215U tanpa GPU.

Optimasi kecepatan (hasil matematika setara, hanya lebih cepat):
  - Attention pakai F.scaled_dot_product_attention (kernel fused PyTorch).
  - KV-cache: saat generate, token lama tidak dihitung ulang setiap langkah.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Transformer block: causal self-attention + MLP, pre-norm."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.p = dropout
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, past=None, is_causal=False):
        B, T, C = x.shape
        h = self.ln1(x)

        # ---- attention (manual qkv + SDPA fast path) ----
        q, k, v = self.qkv(h).split(C, dim=-1)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        if past is not None:                      # KV-cache: sambung token lama
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal,
            dropout_p=self.p if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(y)

        # ---- MLP ----
        x = x + self.mlp(self.ln2(x))
        return x, (k, v)


class FozanMini(nn.Module):
    def __init__(self, vocab_size, dim=128, heads=4, layers=4,
                 block_size=256, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(block_size, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(dim, heads, dropout)
                                     for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        # weight tying: embedding <-> output head
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, loss_mask=None,
                past=None, return_kv=False):
        """past: daftar (k, v) per layer (KV-cache). is_causal otomatis:
        True saat prefill/training, False saat decode 1 token dengan cache."""
        B, T = idx.shape
        pos0 = 0 if past is None else past[0][0].shape[2]
        assert pos0 + T <= self.block_size, "sequence melebihi block_size"

        x = self.tok(idx) + self.pos(torch.arange(pos0, pos0 + T,
                                                  device=idx.device))
        x = self.drop(x)
        new_kvs = []
        causal = past is None  # prefill = causal, decode 1 token = tanpa mask
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, past=(past[i] if past is not None else None),
                        is_causal=causal)
            new_kvs.append(kv)
        x = self.ln_f(x)

        logits = self.head(x)
        loss = None
        if targets is not None:
            ce = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                reduction="none")
            if loss_mask is not None:
                # instruction fine-tuning: loss hanya di token jawaban asisten
                m = loss_mask.reshape(-1).float()
                loss = (ce * m).sum() / m.sum().clamp(min=1.0)
            else:
                loss = ce.mean()
        if return_kv:
            return logits, loss, new_kvs
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens=200, temperature=0.8, top_k=None,
                 stop_char=None):
        """Sampling token demi token (char demi char) dengan KV-cache.

        Kalau total panjang melebihi block_size, fallback ke sliding window
        (hitung ulang 192 token terakhir) — sama seperti perilaku lama."""
        sample = lambda logits: self._sample(logits, temperature, top_k)

        logits, _, kv = self.forward(idx, return_kv=True)
        next_id = sample(logits[:, -1, :])
        idx = torch.cat([idx, next_id], dim=1)
        done = stop_char is not None and next_id.item() == stop_char

        for _ in range(max_new_tokens - 1):
            if done:
                break
            pos0 = kv[0][0].shape[2]
            if pos0 + 1 > self.block_size:
                # window penuh: hitung ulang block_size token terakhir
                logits, _, kv = self.forward(idx[:, -self.block_size:],
                                             return_kv=True)
            else:
                logits, _, kv = self.forward(next_id, past=kv, return_kv=True)
            next_id = sample(logits[:, -1, :])
            idx = torch.cat([idx, next_id], dim=1)
            done = stop_char is not None and next_id.item() == stop_char
        return idx

    @staticmethod
    def _sample(logits, temperature, top_k):
        logits = logits / max(temperature, 1e-6)
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1)
