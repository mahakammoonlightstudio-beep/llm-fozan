"""
fozan/bpe.py — pelatih algoritma BPE (Byte Pair Encoding) level karakter.

Ini jantung v3. Inti idenya:

  1. Pre-tokenisasi menjaga batas kata: spasi melekat di depan kata
     (" Halo", " kamu"), tanda baca & digit jadi pre-token sendiri.
     Merge TIDAK PERNAH menyeberangi batas pre-token, jadi hasilnya unit
     seperti kata/sub-kata ("kamu", "merangk", "ing") — bukan potongan
     acak yang menyambung dua kata.
  2. Algoritma BPE klasik: hitung pasangan simbol bersebelahan, gabungkan
     yang paling sering, ulang sampai target vocab tercapai. Pasangan yang
     sering pada bahasa Indonesia = suku kata & kata utuh.
  3. Efisiensi: pasangan diindeks ke kata-kata yang memilikinya, jadi tiap
     merge hanya menyentuh kata yang terdampak (bukan memindai seluruh
     korpus), dan pemilihan pasangan terbaik memakai max-heap dengan
     entri basi (lazy invalidation). Korpus ratusan ribu karakter selesai
     dalam hitungan detik, murni Python tanpa dependensi baru.

Simbol adalah string biasa (spasi literal di dalam simbol, mis. " kamu"),
jadi decode cukup menggabungkan string tanpa trik penggantian karakter.
"""
from __future__ import annotations

import heapq
import re
from collections import Counter

# \w mengikuti unicode: mencakup huruf latin, digit, dan underscore.
# Alternatif dipakai berurutan: kata (ops. spasi depan) | tanda tunggal
# (ops. spasi depan) | run whitespace (newline, spasi ganda, dst.).
PRETOKEN_RE = re.compile(r" ?\w+| ?[^\w\s]|\s+")


def pretokenize(text: str) -> list[str]:
    """Pecah teks menjadi pre-token: unit terkecil sebelum merge BPE."""
    return PRETOKEN_RE.findall(text)


def _merge_symbols(parts: list[str], a: str, b: str) -> list[str]:
    """Gabungkan SEMUA kemunculan pasangan (a, b) berurutan, kiri ke kanan."""
    out, j, n = [], 0, len(parts)
    while j < n:
        if j < n - 1 and parts[j] == a and parts[j + 1] == b:
            out.append(a + b)
            j += 2
        else:
            out.append(parts[j])
            j += 1
    return out


def train(texts, num_merges: int, min_pair_count: int = 2,
          log_every: int = 0) -> list[tuple[str, str]]:
    """Latih BPE: kembalikan daftar merge [(a, b), ...] sesuai prioritas.

    texts      : iterable teks (bisa generator) — frekuensi pre-token dihitung
                 dari seluruh isinya (ulangi teks penting di sisi pemanggil
                 untuk menaikkan bobotnya).
    num_merges : jumlah merge yang ditargetkan (berhenti lebih awal kalau
                 tidak ada pasangan yang cukup sering).
    min_pair_count : pasangan harus muncul minimal sebanyak ini untuk digabung.
    """
    if num_merges <= 0:
        return []

    # ---- 1. frekuensi pre-token unik ----
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(pretokenize(t))
    words = list(counts)                    # urutan deterministik (Counter)
    freq = [counts[w] for w in words]
    parts = [list(w) for w in words]

    # ---- 2. indeks pasangan awal: count + kata-kata pemiliknya ----
    pair_count: dict[tuple[str, str], int] = {}
    pair_where: dict[tuple[str, str], set[int]] = {}
    for idx, sym in enumerate(parts):
        c = freq[idx]
        for p in zip(sym, sym[1:]):
            pair_count[p] = pair_count.get(p, 0) + c
            pair_where.setdefault(p, set()).add(idx)

    # ---- 3. max-heap dengan entri basi (lazy invalidation) ----
    heap = [(-c, p) for p, c in pair_count.items()]
    heapq.heapify(heap)
    merges: list[tuple[str, str]] = []

    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        c = pair_count.get(pair, 0)
        if c <= 0 or -neg != c:
            continue                        # entri basi -> lewati
        if c < min_pair_count:
            break
        a, b = pair
        new = a + b
        merges.append(pair)

        # 3a. hanya kata yang memuat pasangan ini yang berubah
        affected = pair_where.pop(pair, set())
        for idx in affected:
            sym = parts[idx]
            w = freq[idx]
            for p in zip(sym, sym[1:]):
                left = pair_count.get(p, 0) - w
                if left > 0:
                    pair_count[p] = left
                else:
                    pair_count.pop(p, None)
                where = pair_where.get(p)
                if where is not None:
                    where.discard(idx)
                    if not where:
                        pair_where.pop(p, None)
            sym2 = _merge_symbols(sym, a, b)
            parts[idx] = sym2
            for p in zip(sym2, sym2[1:]):
                pair_count[p] = pair_count.get(p, 0) + w
                pair_where.setdefault(p, set()).add(idx)
                heapq.heappush(heap, (-pair_count[p], p))

        pair_count.pop(pair, None)
        if log_every and len(merges) % log_every == 0:
            print(f"  [BPE] merge {len(merges):5d}/{num_merges} "
                  f"| '{a}{b}' x{c}")

    return merges


def encode_pretoken(pretok: str, ranks: dict, stoi: dict, unk_id: int,
                    cache: dict | None = None) -> list[int]:
    """Encode satu pre-token dengan urutan merge sesuai prioritas latih.

    Merge diterapkan dari rank terkecil (paling sering saat training) sampai
    tidak ada pasangan bersebelahan yang punya merge lagi — definisi baku
    encoding BPE. Hasil per pre-token di-cache (chat & training memakai
    kata yang sama berulang-ulang).
    """
    if cache is not None and pretok in cache:
        return cache[pretok]

    parts = list(pretok)
    while len(parts) > 1:
        best_rank, best_i = None, None
        for i in range(len(parts) - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_i = r, i
        if best_rank is None:
            break
        a, b = parts[best_i], parts[best_i + 1]
        parts = _merge_symbols(parts, a, b)

    ids = [stoi.get(s, unk_id) for s in parts]
    if cache is not None:
        cache[pretok] = ids
    return ids
