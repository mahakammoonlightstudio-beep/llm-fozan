# Legacy — Fozan v1

Isi folder ini adalah versi lama, disimpan hanya untuk referensi.
**Tidak dipakai oleh pipeline sekarang** dan aman dihapus.

| File | Keterangan |
|---|---|
| `model.py`, `tokenizer.py`, `prepare.py`, `pretrain.py`, `finetune.py`, `train.py`, `evaluate.py`, `chat.py`, `smoke_test.py` | kode v1 (arsitektur LayerNorm + GELU + tabel posisi, konteks 192) |
| `fozan_pretrain.pt`, `fozan_mini.pt` | checkpoint v1 — **tidak bisa dimuat** model baru (RoPE menggantikan tabel posisi) |
| `fix_ckpt.py` | patch sekali pakai untuk bug `block_size` di checkpoint v1 |

Kenapa v1 ditinggalkan dan apa yang salah di dalamnya:
lihat `docs/DIAGNOSIS.md` di root proyek.

Kalau ingin mengulang hasil v1 persis, jalankan script di sini dari root
proyek **setelah** menyalin dataset ke nama lama:
`fozan_mini_conversation_dataset.txt`, `fozan_mini_mathematics_dataset.txt`,
dan `data/vocab.json` dari `data/prepared/`.
