"""
fozan/probes.py — probe kualitas generasi saat training.

Probe ini SENGAJA tidak ada di `data/datasets/conversation.txt` dan tidak
sama dengan `TESTS` di `scripts/evaluate.py`:

  * supaya skornya mengukur kemampuan membentuk jawaban, bukan hafalan,
  * supaya set evaluasi akhir tidak bocor ke proses pemilihan checkpoint.

Jawaban dihasilkan greedy (top-k 1), jadi skornya deterministik dan tidak
bergantung pada keberuntungan sampling. Satu probe dianggap kena kalau salah
satu kata kuncinya muncul di jawaban.
"""
from __future__ import annotations

from .chat import generate_answer

# (pertanyaan, kata kunci yang salah satunya harus muncul)
PROBES = [
    ("Siapa nama kamu?", ["fozan"]),
    ("Kamu itu apa?", ["asisten", "fozan", "program"]),
    ("Bisa bantu apa aja?", ["bisa", "bantu", "tulis", "jelas"]),
    ("Apa kamu bisa bohong?", ["tidak"]),
    ("Aku kalah lomba.", ["maaf", "sedih", "kecewa", "cerita", "berat"]),
    ("Apa bahasa Inggrisnya buku?", ["book"]),
    ("Ringkas: Toko itu tutup karena listrik padam.",
     ["toko", "tutup", "listrik", "padam"]),
    ("Jelaskan apa itu komputer.",
     ["komputer", "mesin", "data", "program"]),
]

LEAK_MARKERS = ("<USER>", "<ASST>", "<END>", "USER:", "ASSISTANT:")


def score_probes(model, tokenizer, probes=None, max_new_tokens=64) -> dict:
    """Jalankan semua probe pada model (biasanya bobot EMA) -> skor ringkas."""
    probes = PROBES if probes is None else probes
    hits, leaks, samples = 0, 0, []
    for question, keys in probes:
        answer = generate_answer(
            model, tokenizer, question, temperature=0.01, top_k=1, top_p=1.0,
            repetition_penalty=1.25, max_new_tokens=max_new_tokens)
        leaked = any(m in answer for m in LEAK_MARKERS)
        # jawaban yang membocorkan marker atau kosong TIDAK dihitung kena,
        # walaupun kebetulan mengandung kata kunci.
        ok = (bool(answer.strip()) and not leaked
              and any(k.lower() in answer.lower() for k in keys))
        hits += ok
        leaks += leaked
        samples.append((question, answer, bool(ok)))
    total = max(len(probes), 1)
    return {"score": hits / total, "hits": hits, "total": total,
            "leaks": leaks, "samples": samples}
