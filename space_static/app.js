import { finishAnswer, loadModel } from "./model.js";

const els = {
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  messages: document.getElementById("messages"),
  input: document.getElementById("input"),
  form: document.getElementById("chatForm"),
  sendBtn: document.getElementById("sendBtn"),
  clearBtn: document.getElementById("clearBtn"),
  examples: document.getElementById("examples"),
  temperature: document.getElementById("temperature"),
  temperatureValue: document.getElementById("temperatureValue"),
  maxTokens: document.getElementById("maxTokens"),
  maxTokensValue: document.getElementById("maxTokensValue"),
  topK: document.getElementById("topK"),
  topKValue: document.getElementById("topKValue"),
  topP: document.getElementById("topP"),
  topPValue: document.getElementById("topPValue"),
  repetition: document.getElementById("repetition"),
  repetitionValue: document.getElementById("repetitionValue"),
};

const WELCOME_HTML = els.messages.innerHTML;
const TYPING_HTML = '<span class="typing" aria-label="Fozan sedang menulis"><i></i><i></i><i></i></span>';

let model = null;
let busy = false;

function setStatus(text, state) {
  els.statusText.textContent = text;
  els.statusDot.className = `status-dot is-${state}`;
}

function setInteractive(enabled) {
  els.input.disabled = !enabled;
  els.sendBtn.disabled = !enabled || busy;
  els.clearBtn.disabled = !enabled || busy;
  els.examples.querySelectorAll("button").forEach((button) => {
    button.disabled = !enabled || busy;
  });
  if (enabled) els.input.focus();
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

function addMessage(role, text) {
  const article = document.createElement("article");
  article.className = `msg is-${role}`;

  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "user" ? "K" : "F";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (text) {
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    bubble.appendChild(paragraph);
  }

  article.append(avatar, bubble);
  els.messages.appendChild(article);
  scrollToBottom();
  return { article, bubble };
}

function addMeta(bubble, text) {
  const meta = document.createElement("span");
  meta.className = "bubble-meta";
  meta.textContent = text;
  bubble.appendChild(meta);
}

function readOptions() {
  return {
    temperature: Number(els.temperature.value),
    maxNewTokens: Number(els.maxTokens.value),
    topK: Number(els.topK.value),
    topP: Number(els.topP.value),
    repetitionPenalty: Number(els.repetition.value),
  };
}

function number(value, digits) {
  return Number(value).toFixed(digits).replace(".", ",");
}

function paintSlider(input) {
  const min = Number(input.min);
  const max = Number(input.max);
  const pct = ((Number(input.value) - min) / (max - min)) * 100;
  input.style.setProperty("--pct", `${Math.max(0, Math.min(100, pct))}%`);
}

function syncControls() {
  els.temperatureValue.textContent = number(els.temperature.value, 2);
  els.maxTokensValue.textContent = `${els.maxTokens.value} token`;
  els.topKValue.textContent = els.topK.value;
  els.topPValue.textContent = number(els.topP.value, 2);
  els.repetitionValue.textContent = number(els.repetition.value, 2);
  [
    els.temperature,
    els.maxTokens,
    els.topK,
    els.topP,
    els.repetition,
  ].forEach(paintSlider);
}

function autoResize() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 132)}px`;
}

async function send(text) {
  const question = String(text ?? "").trim();
  if (!model || busy || !question) return;

  busy = true;
  setStatus("Fozan sedang menulis…", "busy");
  setInteractive(true);
  els.sendBtn.disabled = true;
  els.clearBtn.disabled = true;
  els.examples.querySelectorAll("button").forEach((button) => {
    button.disabled = true;
  });

  addMessage("user", question);
  const { bubble } = addMessage("assistant", null);
  bubble.innerHTML = TYPING_HTML;

  const unknown = model.tokenizer.unknownChars(question);
  const started = performance.now();
  let streamed = false;

  try {
    const promptIds = model.tokenizer.encodePrompt(question);
    if (promptIds.length >= model.blockSize) {
      throw new Error(
        "Pertanyaan terlalu panjang untuk konteks 384 karakter. Coba versi yang lebih singkat.",
      );
    }

    const result = await model.generate(promptIds, readOptions(), (partial) => {
      const clean = finishAnswer(partial);
      if (clean) {
        streamed = true;
        bubble.textContent = clean;
        scrollToBottom();
      }
    });

    const answer = finishAnswer(result.text);
    bubble.textContent =
      answer || "(Fozan tidak menghasilkan jawaban. Coba pertanyaan lain, ya.)";

    const elapsed = ((performance.now() - started) / 1000).toFixed(1).replace(".", ",");
    const notes = [`${result.ids.length} token`, `${elapsed} dtk`];
    if (unknown.length) notes.push(`${unknown.length} karakter dilewati`);
    addMeta(bubble, notes.join(" · "));

    setStatus(`Siap · jawaban terakhir ${result.ids.length} token`, "ready");
    scrollToBottom();
  } catch (error) {
    console.error(error);
    bubble.textContent = `Maaf, terjadi kesalahan: ${error.message || error}`;
    setStatus("Terjadi kesalahan saat menghasilkan jawaban", "error");
    scrollToBottom();
  } finally {
    busy = false;
    setInteractive(true);
    els.input.focus();
    if (!streamed && !els.statusDot.classList.contains("is-error")) {
      setStatus("Siap · 735.232 parameter · berjalan lokal", "ready");
    }
  }
}

function clearChat() {
  if (busy) return;
  els.messages.innerHTML = WELCOME_HTML;
  els.input.value = "";
  autoResize();
  setStatus("Siap · 735.232 parameter · berjalan lokal", "ready");
  els.input.focus();
}

async function boot() {
  setStatus("Mengunduh model 2,9 MB…", "loading");
  setInteractive(false);
  syncControls();

  try {
    model = await loadModel("./model.safetensors", "./vocab.json", "./config.json");
    setStatus("Siap · 735.232 parameter · berjalan lokal", "ready");
    setInteractive(true);
    els.input.placeholder = "Tanya sesuatu… (Enter untuk kirim)";
  } catch (error) {
    console.error(error);
    setStatus("Model gagal dimuat", "error");
    els.input.placeholder = "Model belum siap…";
    const { bubble } = addMessage("assistant", null);
    const heading = document.createElement("p");
    heading.innerHTML = "<strong>Model gagal dimuat.</strong>";
    const detail = document.createElement("p");
    detail.textContent =
      "Pastikan model.safetensors, vocab.json, dan config.json ada di Space ini, lalu muat ulang halaman. " +
      (error.message || error);
    bubble.append(heading, detail);
    scrollToBottom();
  }
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = els.input.value;
  els.input.value = "";
  autoResize();
  void send(question);
});

els.input.addEventListener("input", autoResize);

els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!els.sendBtn.disabled) els.form.requestSubmit();
  }
});

els.clearBtn.addEventListener("click", clearChat);

els.examples.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-prompt]");
  if (!button || busy || !model) return;
  els.input.value = button.dataset.prompt;
  autoResize();
  void send(button.dataset.prompt);
  els.input.value = "";
  autoResize();
});

[
  els.temperature,
  els.maxTokens,
  els.topK,
  els.topP,
  els.repetition,
].forEach((input) => {
  input.addEventListener("input", syncControls);
});

syncControls();
void boot();
