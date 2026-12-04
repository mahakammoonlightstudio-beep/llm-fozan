"""
fozan/probes.py — probe kualitas generasi saat training.

Probe dipakai `scripts/finetune.py` untuk memilih checkpoint. Daftar ini
sengaja berisi PARAFRASE dari kemampuan inti, bukan pertanyaan yang ada di
`data/datasets/*.txt`. Aturannya:

  * **held-out** — jangan ambil pertanyaan dari `data/datasets/*.txt`, supaya
    skornya mengukur kemampuan membentuk jawaban, bukan hafalan;
  * `tools/check_dataset.py` menolak probe yang muncul persis di SFT;
  * satu probe = (pertanyaan, daftar kata kunci alternatif);
  * jawaban dihasilkan greedy (top-k 1) sehingga skornya deterministik;
  * probe dianggap kena kalau salah satu kata kuncinya muncul di jawaban.
"""
from __future__ import annotations

from .chat import generate_answer

# (pertanyaan, kata kunci yang salah satunya harus muncul)
# Sengaja parafrase dan TIDAK ada di data/datasets/meme_id.txt. Fokusnya
# kemampuan meme: identitas, penjelasan istilah, caption, reaksi, dan chat.
# Parafrase held-out. Jangan samakan string-nya dengan core/generated SFT:
# check_dataset.py akan menolak probe yang bocor.
PROBES = [
    ("Sebutkan siapa dirimu.", ["fozan", "meme", "model", "mini", "asisten"]),
    ("Coba jelaskan arti meme dengan bahasamu sendiri.",
     ["lucu", "internet", "lelucon", "gambar", "teks"]),
    ("Kemampuan apa yang kamu miliki?",
     ["meme", "caption", "jelaskan", "reaksi", "bantu"]),
    ("Tolong buat caption receh soal lembur di kantor.",
     ["kerja", "lembur", "kantor", "capek", "deadline"]),
    ("Wkwk itu artinya apa ya?", ["tawa", "lucu", "ketawa", "ngakak"]),
    ("Kalau ada meme kucing, reaksi lucu apa yang pas?",
     ["lucu", "kucing", "ngakak", "gemas", "wkwk"]),
    ("Stonks itu istilah apa?",
     ["saham", "uang", "investasi", "stonks", "finansial"]),
    ("Kasih satu ide meme buat anak kuliah.",
     ["mahasiswa", "kampus", "kuliah", "tugas", "skripsi"]),
    ("Meme yang menyerang orang itu disebut apa?",
     ["toxic", "kasar", "menghina", "jangan", "hati"]),
    ("Meme apa yang cocok dikirim ke teman?",
     ["meme", "lucu", "kirim", "ngakak", "cocok"]),
    ("Meme soal tidur biasanya menyampaikan pesan apa?",
     ["tidur", "capek", "istirahat", "ngantuk", "kasur"]),
    ("Buatkan teks meme soal makanan.",
     ["makan", "nasi", "lapar", "mie", "enak"]),
    ("SpongeBob sering dipakai untuk meme apa?",
     ["spongebob", "lucu", "karakter", "meme", "kartun"]),
    ("Makasih banyak, ya.", ["sama", "senang", "bantu", "meme", "siap"]),
]

LEAK_MARKERS = ("<USER>", "<ASST>", "<END>", "<UNK>", "USER:", "ASSISTANT:")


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
