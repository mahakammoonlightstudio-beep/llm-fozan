---
title: Fozan Mini Demo
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: mit
short_description: Demo in-browser mini-LLM 735K parameter
---

# 🤖 Fozan Mini — Demo In-Browser

Demo interaktif **Fozan Mini**, mini-LLM **735.232 parameter** bahasa
Indonesia yang dilatih dari nol di CPU laptop (Intel i3-1215U, 8 GB RAM,
tanpa GPU).

Space ini **statis**: tidak ada server inferensi. Bobot `model.safetensors`
(2,9 MB) diunduh sekali, lalu seluruh forward pass — tokenizer char-level,
RoPE, GQA, SwiGLU, RMSNorm, dan sampling — dijalankan dengan JavaScript di
browser pengunjung. Pertanyaan tidak dikirim ke mana pun.

## Yang bisa dicoba

- Sapaan, perkenalan diri, dan pertanyaan tentang kemampuan model
- Terjemahan dan ringkasan kalimat pendek
- Pertanyaan sederhana yang mirip pola dataset
- Pengaturan sampling: temperature, top-k, top-p, repetition penalty

## Batasan

Model hanya dilatih dari **225 contoh percakapan pendek**. Pertanyaan di luar
pola dataset kemungkinan besar dijawab ngawur. Jangan gunakan output untuk
fakta penting, hitungan besar, atau nasihat apa pun.

## Tautan

- **Model:** https://huggingface.co/MrFozan/fozan-mini
- **Dataset:** https://huggingface.co/datasets/MrFozan/fozan-mini-dataset
- **Kode:** https://github.com/mahakammoonlightstudio-beep/llm-fozan

## Dukung

- 🇮🇩 Saweria — https://saweria.co/MahakamMoonStudio
- 🌍 PayPal — https://www.paypal.com/paypalme/mrfozan
- 🎁 Sociabuzz — https://sociabuzz.com/mahakam_moonlight_studio/tribe
