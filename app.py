"""
app.py — demo web Fozan Mini (Gradio) untuk Hugging Face Spaces.

Untuk HF Spaces: file ini HARUS di root repo Space, bersama
   app.py, requirements.txt, fozan/, checkpoints/fozan_mini.pt
(lihat README bagian "Upload ke Hugging Face").

Jalankan lokal:
  pip install gradio
  python app.py
"""
from __future__ import annotations

import warnings

import gradio as gr

from fozan.chat import ChatEngine
from fozan.config import MODEL_CKPT
from fozan.console import enable_utf8

enable_utf8()

warnings.filterwarnings("ignore", message=".*torch.ao.quantization.*")

ERROR_TEXT = ("Model belum bisa dimuat: {err}\n\n"
              "Latih dulu di mesinmu:\n"
              "  python scripts/prepare.py\n"
              "  python scripts/pretrain.py\n"
              "  python scripts/finetune.py")

try:
    ENGINE = ChatEngine(MODEL_CKPT)
    LOAD_ERROR = None
except SystemExit as exc:  # checkpoint belum ada / format lama
    ENGINE, LOAD_ERROR = None, str(exc)


PARAMS = f"{ENGINE.params:,}" if ENGINE is not None else "?"


def respond(message, history, temperature, max_tokens, top_k, top_p, rep):
    if ENGINE is None:
        return ERROR_TEXT.format(err=LOAD_ERROR)
    return ENGINE.answer(message, temperature=temperature,
                         max_new_tokens=int(max_tokens), top_k=int(top_k),
                         top_p=top_p, repetition_penalty=rep) or \
        "(Fozan bingung, coba tanya lain...)"


EXAMPLES = [
    "Halo, Fozan!",
    "Siapa kamu?",
    "Apa saja yang bisa kamu lakukan?",
    "Aku capek banget hari ini.",
    "Terjemahkan selamat pagi.",
    "Ringkas: Karena hujan deras, acara di lapangan dipindah ke aula.",
]

with gr.Blocks(title="Fozan Mini LLM") as demo:
    gr.Markdown(
        f"""
        # 🤖 Fozan Mini
        LLM **{PARAMS} parameter** yang dilatih **dari nol di CPU laptop**
        (Intel i3-1215U, tanpa GPU) dengan dataset bahasa Indonesia.
        Arsitektur: RoPE + GQA + SwiGLU + RMSNorm (lihat `fozan/model.py`).

        ⚠️ Model ini dilatih dari 186 contoh percakapan — pertanyaan di luar
        dataset kemungkinan besar dijawab ngawur. Itu batas data, bukan bug.
        """)
    gr.ChatInterface(
        respond,
        examples=EXAMPLES,
        additional_inputs=[
            gr.Slider(0.05, 1.0, value=0.3, step=0.05,
                      label="Temperature (kecil = konsisten, besar = kreatif)"),
            gr.Slider(40, 300, value=160, step=20, label="Panjang jawaban (maks token)"),
            gr.Slider(1, 60, value=20, step=1, label="Top-k"),
            gr.Slider(0.3, 1.0, value=0.85, step=0.05, label="Top-p"),
            gr.Slider(1.0, 1.6, value=1.25, step=0.05, label="Repetition penalty"),
        ],
        title=None,
    )
    gr.Markdown(
        """
        ---
        ### 🤝 Dukung perkembangan Fozan
        Proyek ini dikembangkan sendirian di laptop biasa — open source
        sepenuhnya di bawah lisensi MIT.

        🇮🇩 [Saweria](https://saweria.co/MahakamMoonStudio) &nbsp;|&nbsp;
        🌍 [PayPal](https://www.paypal.com/paypalme/mrfozan) &nbsp;|&nbsp;
        🎁 [Sociabuzz](https://sociabuzz.com/mahakam_moonlight_studio/tribe)

        Kode & bobot model:
        [GitHub](https://github.com/mahakammoonlightstudio-beep/llm-fozan)
        """)

if __name__ == "__main__":
    demo.launch()
