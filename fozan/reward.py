"""
fozan/reward.py — fungsi reward rubric untuk RL berbasis reward (Tahap 5c).

Reward ditulis sebagai RUBRIK yang bisa diaudit, bukan jaringan reward yang
dilatih (itu butuh data preferensi besar). Rubric menilai:

  +1.0  jawaban ada dan tidak membocorkan marker format
  -1.0  mengulang pertanyaan (echo)
  +1.0  gaya sesuai: pertanyaan definisi dijawab dengan "adalah/artinya"
  +0.5  topik menempel: kata isi dari pertanyaan muncul di jawaban
  +0.5  panjang wajar (15-160 karakter)
  +0.5  tuntas: berakhir dengan tanda kalimat
  -1.0  repetitive: bigram berulang ekstrim (model muter di satu kata)

Skor dipotong ke [0, 3]. Yang penting: reward ini harus GAMPANG DIBACA —
kalau model dapat skor rendah, kita tahu persis kenapa.
"""
from __future__ import annotations

import re

LEAK_MARKERS = ("<USER>", "<ASST>", "<END>", "USER:", "ASSISTANT:")

# kata tugas yang tidak boleh dihitung sebagai "topik"
_STOP = {"apa", "itu", "arti", "kata", "sih", "maksud", "yang", "kamu",
         "aku", "bisa", "tolong", "dong", "ya", "apa"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def score_answer(question: str, answer: str) -> float:
    """Skor satu jawaban terhadap pertanyaannya, rentang [0, 3]."""
    a = (answer or "").strip()
    if not a:
        return 0.0
    if any(m in a for m in LEAK_MARKERS):
        return 0.0
    score = 1.0

    q = norm(question)
    an = a.lower()

    if q and norm(q) in norm(a):
        score -= 1.0  # mengulang pertanyaan, bukan menjawab

    # gaya: pertanyaan definisi diharapkan dijawab dengan pola definisi
    is_definition = (q.startswith("apa itu") or "apa arti" in q
                     or "itu apa" in q or "apa maksud" in q
                     or "artinya apa" in q)
    if is_definition and re.search(r"\b(adalah|artinya|yaitu|ialah)\b", an):
        score += 1.0

    # topik: satu kata isi (>= 4 huruf, bukan kata tugas) dari pertanyaan
    words = [w for w in re.findall(r"[a-z]{4,}", q) if w not in _STOP]
    if words and any(w in an for w in words):
        score += 0.5

    n = len(a)
    if 15 <= n <= 160:
        score += 0.5
    if n > 200:
        score -= 0.5
    if a[-1] in ".!?":
        score += 0.5

    # repetisi: bigram terlalu berulang = jawaban muter
    toks = an.split()
    if len(toks) >= 6:
        bigrams = list(zip(toks, toks[1:]))
        if len(set(bigrams)) / len(bigrams) < 0.6:
            score -= 1.0

    return max(0.0, min(3.0, score))


def topic_word(question: str) -> str:
    """Kata isi terpanjang dari pertanyaan (untuk log / laporan)."""
    words = [w for w in re.findall(r"[a-z]{4,}", norm(question))
             if w not in _STOP]
    return max(words, key=len) if words else ""
