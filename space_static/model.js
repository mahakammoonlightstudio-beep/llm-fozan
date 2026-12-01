// model.js — inferensi FozanGPT murni JavaScript, tanpa dependensi.
//
// Arsitektur: decoder transformer pre-norm, RoPE, GQA (4 query / 2 KV head),
// SwiGLU, RMSNorm + QK-norm, weight tying. Semua bobot dibaca dari
// model.safetensors (F32) yang dihasilkan scripts/build_hf_static_space.py.
//
// Modul ini sengaja tidak menyentuh DOM supaya bisa diuji dengan Node.

export const TOKEN = Object.freeze({ PAD: 0, USER: 1, ASST: 2, END: 3 });

const SPECIAL_NAMES = ["<PAD>", "<USER>", "<ASST>", "<END>"];

export class Tokenizer {
  constructor(vocab) {
    this.itos = vocab.itos;
    this.stoi = vocab.stoi;
    this.specialIds = vocab.special || {
      "<PAD>": 0,
      "<USER>": 1,
      "<ASST>": 2,
      "<END>": 3,
    };
    // Python mengurutkan token spesial dari yang terpanjang. Semua sama
    // panjang di sini, jadi urutan aslinya dipertahankan (sort stabil).
    this.specials = [...SPECIAL_NAMES].sort((a, b) => b.length - a.length);
    this.spaceIds = this.encode(" ");
    this.newlineId = this.stoi["\n"];
  }

  encode(text) {
    const ids = [];
    let i = 0;
    while (i < text.length) {
      let matched = false;
      for (const special of this.specials) {
        if (text.startsWith(special, i)) {
          ids.push(this.specialIds[special]);
          i += special.length;
          matched = true;
          break;
        }
      }
      if (matched) continue;
      const id = this.stoi[text[i]];
      if (id !== undefined) ids.push(id);
      i += 1;
    }
    return ids;
  }

  encodePrompt(text) {
    return [
      this.specialIds["<USER>"],
      ...this.encode(" " + text.trim()),
      this.specialIds["<END>"],
      this.specialIds["<ASST>"],
      ...this.spaceIds,
    ];
  }

  decode(ids) {
    let out = "";
    for (const id of ids) out += this.itos[id] ?? "";
    return out;
  }

  unknownChars(text) {
    let stripped = text;
    for (const special of this.specials) stripped = stripped.split(special).join("");
    return [...new Set([...stripped].filter((ch) => !(ch in this.stoi)))];
  }
}

// ---------------------------------------------------------------------------
// Safetensors: 8 byte header length + JSON header + data mentah.
// ---------------------------------------------------------------------------
export function parseSafetensors(buffer) {
  const view = new DataView(buffer);
  const headerLength = Number(view.getBigUint64(0, true));
  const headerBytes = new Uint8Array(buffer, 8, headerLength);
  const header = JSON.parse(new TextDecoder("utf-8").decode(headerBytes));
  const dataStart = 8 + headerLength;
  const tensors = {};
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const [start, end] = info.data_offsets;
    if (info.dtype !== "F32") {
      throw new Error(`Tensor ${name} bukan F32 (${info.dtype}); exporter salah.`);
    }
    tensors[name] = new Float32Array(buffer, dataStart + start, (end - start) / 4);
  }
  return tensors;
}

// ---------------------------------------------------------------------------
// Sampling — meniru FozanGPT._sample di PyTorch.
// ---------------------------------------------------------------------------
export function sampleLogits(logits, opts = {}, previous = []) {
  const n = logits.length;
  const out = Float32Array.from(logits);

  const temperature = Math.max(opts.temperature ?? 0.3, 1e-5);
  const repetition = opts.repetitionPenalty ?? 1.25;
  if (repetition && repetition !== 1 && previous.length) {
    for (const id of new Set(previous)) {
      out[id] = out[id] < 0 ? out[id] * repetition : out[id] / repetition;
    }
  }

  for (let i = 0; i < n; i += 1) out[i] /= temperature;

  const topK = opts.topK ?? 20;
  if (topK && topK < n) {
    const sorted = Array.from(out).sort((a, b) => b - a);
    const kth = sorted[topK - 1];
    for (let i = 0; i < n; i += 1) if (out[i] < kth) out[i] = -Infinity;
  }

  const topP = opts.topP ?? 0.85;
  if (topP > 0 && topP < 1) {
    const order = Array.from({ length: n }, (_, i) => i).sort(
      (a, b) => out[b] - out[a],
    );
    let max = out[order[0]];
    let sum = 0;
    const probs = new Float32Array(n);
    for (const id of order) {
      const p = Math.exp(out[id] - max);
      probs[id] = p;
      sum += p;
    }
    let prefix = 0;
    const keep = new Uint8Array(n);
    for (const id of order) {
      // PyTorch: drop jika (cumsum sebelum token ini) > top_p.
      if (prefix <= topP) keep[id] = 1;
      prefix += probs[id] / sum;
    }
    for (let i = 0; i < n; i += 1) if (!keep[i]) out[i] = -Infinity;
  }

  let max = -Infinity;
  for (let i = 0; i < n; i += 1) if (out[i] > max) max = out[i];
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const p = Math.exp(out[i] - max);
    out[i] = p;
    sum += p;
  }
  let r = Math.random() * sum;
  for (let i = 0; i < n; i += 1) {
    r -= out[i];
    if (r <= 0) return i;
  }
  return n - 1;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
export class FozanModel {
  constructor(tensors, config, tokenizer) {
    this.t = tensors;
    this.cfg = config;
    this.tokenizer = tokenizer;

    this.dim = config.hidden_size;
    this.layers = config.num_hidden_layers;
    this.heads = config.num_attention_heads;
    this.kvHeads = config.num_key_value_heads;
    this.headDim = config.head_dim;
    this.hiddenDim = config.intermediate_size;
    this.vocabSize = config.vocab_size;
    this.blockSize = config.max_position_embeddings;
    this.ropeBase = config.rope_theta;
    this.eps = config.rms_norm_eps ?? 1e-6;
    this.rep = this.heads / this.kvHeads;
    this.qDim = this.heads * this.headDim;
    this.kvDim = this.kvHeads * this.headDim;

    // Tabel RoPE: cos/sin diduplikasi di dua paruh, sama seperti rope_tables().
    this.cos = new Float32Array(this.blockSize * this.headDim);
    this.sin = new Float32Array(this.blockSize * this.headDim);
    const half = this.headDim / 2;
    for (let pos = 0; pos < this.blockSize; pos += 1) {
      for (let i = 0; i < half; i += 1) {
        const angle = pos / Math.pow(this.ropeBase, i / half);
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        this.cos[pos * this.headDim + i] = c;
        this.cos[pos * this.headDim + i + half] = c;
        this.sin[pos * this.headDim + i] = s;
        this.sin[pos * this.headDim + i + half] = s;
      }
    }
  }

  _rmsNorm(x, weight, out) {
    let sumSq = 0;
    for (let i = 0; i < this.dim; i += 1) sumSq += x[i] * x[i];
    const scale = 1 / Math.sqrt(sumSq / this.dim + this.eps);
    for (let i = 0; i < this.dim; i += 1) out[i] = x[i] * scale * weight[i];
    return out;
  }

  _linear(x, weight, outDim, inDim, out) {
    for (let o = 0; o < outDim; o += 1) {
      let sum = 0;
      const base = o * inDim;
      for (let i = 0; i < inDim; i += 1) sum += x[i] * weight[base + i];
      out[o] = sum;
    }
    return out;
  }

  _qkNorm(vec, heads, weight) {
    const headDim = this.headDim;
    for (let h = 0; h < heads; h += 1) {
      const base = h * headDim;
      let sumSq = 0;
      for (let i = 0; i < headDim; i += 1) sumSq += vec[base + i] ** 2;
      const scale = 1 / Math.sqrt(sumSq / headDim + this.eps);
      for (let i = 0; i < headDim; i += 1) {
        vec[base + i] *= scale * weight[i];
      }
    }
  }

  _rope(vec, heads, pos) {
    const headDim = this.headDim;
    const half = headDim / 2;
    const tableBase = pos * headDim;
    for (let h = 0; h < heads; h += 1) {
      const base = h * headDim;
      for (let i = 0; i < half; i += 1) {
        const a = vec[base + i];
        const b = vec[base + i + half];
        const c = this.cos[tableBase + i];
        const s = this.sin[tableBase + i];
        vec[base + i] = a * c - b * s;
        vec[base + i + half] = b * c + a * s;
      }
    }
  }

  _attention(q, cacheK, cacheV, pos) {
    const { heads, headDim, blockSize, rep } = this;
    const y = new Float32Array(this.qDim);
    const scores = new Float32Array(pos + 1);
    const scale = 1 / Math.sqrt(headDim);

    for (let h = 0; h < heads; h += 1) {
      const kvHead = Math.floor(h / rep);
      const qBase = h * headDim;
      let maxScore = -Infinity;
      for (let t = 0; t <= pos; t += 1) {
        const kBase = (kvHead * blockSize + t) * headDim;
        let dot = 0;
        for (let d = 0; d < headDim; d += 1) {
          dot += q[qBase + d] * cacheK[kBase + d];
        }
        const score = dot * scale;
        scores[t] = score;
        if (score > maxScore) maxScore = score;
      }
      let sum = 0;
      for (let t = 0; t <= pos; t += 1) {
        const e = Math.exp(scores[t] - maxScore);
        scores[t] = e;
        sum += e;
      }
      for (let d = 0; d < headDim; d += 1) {
        let acc = 0;
        for (let t = 0; t <= pos; t += 1) {
          const vBase = (kvHead * blockSize + t) * headDim;
          acc += (scores[t] / sum) * cacheV[vBase + d];
        }
        y[qBase + d] = acc;
      }
    }
    return y;
  }

  createCaches() {
    const size = this.kvHeads * this.blockSize * this.headDim;
    const k = [];
    const v = [];
    for (let l = 0; l < this.layers; l += 1) {
      k.push(new Float32Array(size));
      v.push(new Float32Array(size));
    }
    return { k, v };
  }

  forward(tokenId, pos, caches) {
    const { dim, hiddenDim, vocabSize, layers, heads, kvHeads, headDim, blockSize } = this;

    const x = new Float32Array(dim);
    const embed = this.t["head.weight"];
    const embedBase = tokenId * dim;
    for (let i = 0; i < dim; i += 1) x[i] = embed[embedBase + i];

    const h = new Float32Array(dim);
    const qkv = new Float32Array((heads + 2 * kvHeads) * headDim);
    const q = new Float32Array(this.qDim);
    const k = new Float32Array(this.kvDim);
    const v = new Float32Array(this.kvDim);

    for (let l = 0; l < layers; l += 1) {
      const prefix = `blocks.${l}.`;

      this._rmsNorm(x, this.t[prefix + "ln1.weight"], h);
      this._linear(h, this.t[prefix + "qkv.weight"], qkv.length, dim, qkv);

      q.set(qkv.subarray(0, this.qDim));
      k.set(qkv.subarray(this.qDim, this.qDim + this.kvDim));
      v.set(qkv.subarray(this.qDim + this.kvDim));

      this._qkNorm(q, heads, this.t[prefix + "qk_norm.weight"]);
      this._qkNorm(k, kvHeads, this.t[prefix + "qk_norm.weight"]);
      this._rope(q, heads, pos);
      this._rope(k, kvHeads, pos);

      const cacheK = caches.k[l];
      const cacheV = caches.v[l];
      for (let hh = 0; hh < kvHeads; hh += 1) {
        const src = hh * headDim;
        const dst = (hh * blockSize + pos) * headDim;
        for (let d = 0; d < headDim; d += 1) {
          cacheK[dst + d] = k[src + d];
          cacheV[dst + d] = v[src + d];
        }
      }

      const y = this._attention(q, cacheK, cacheV, pos);
      this._linear(y, this.t[prefix + "proj.weight"], dim, dim, h);
      for (let i = 0; i < dim; i += 1) x[i] += h[i];

      this._rmsNorm(x, this.t[prefix + "ln2.weight"], h);
      const gate = new Float32Array(hiddenDim);
      const up = new Float32Array(hiddenDim);
      const act = new Float32Array(hiddenDim);
      this._linear(h, this.t[prefix + "w1.weight"], hiddenDim, dim, gate);
      this._linear(h, this.t[prefix + "w3.weight"], hiddenDim, dim, up);
      for (let i = 0; i < hiddenDim; i += 1) {
        const g = gate[i];
        act[i] = (g / (1 + Math.exp(-g))) * up[i];
      }
      this._linear(act, this.t[prefix + "w2.weight"], dim, hiddenDim, h);
      for (let i = 0; i < dim; i += 1) x[i] += h[i];
    }

    this._rmsNorm(x, this.t["ln_f.weight"], h);
    const logits = new Float32Array(vocabSize);
    this._linear(h, this.t["head.weight"], vocabSize, dim, logits);
    return logits;
  }

  async generate(promptIds, opts = {}, onToken = null) {
    const blockSize = this.blockSize;
    const context = promptIds.length > blockSize ? promptIds.slice(-blockSize) : promptIds.slice();
    const caches = this.createCaches();

    let logits = null;
    for (let i = 0; i < context.length; i += 1) {
      logits = this.forward(context[i], i, caches);
    }
    let pos = context.length;

    const stop = new Set(
      [TOKEN.END, TOKEN.ASST, TOKEN.PAD, TOKEN.USER, this.tokenizer.newlineId].filter(
        (id) => id !== undefined,
      ),
    );
    const generated = [];
    const maxNew = Math.max(0, Math.min(opts.maxNewTokens ?? 160, blockSize - pos));

    for (let step = 0; step < maxNew; step += 1) {
      const next = sampleLogits(logits, opts, generated);
      if (stop.has(next)) break;
      generated.push(next);
      if (onToken) onToken(this.tokenizer.decode(generated), generated);
      if (step === maxNew - 1) break;
      logits = this.forward(next, pos, caches);
      pos += 1;
      // Beri kesempatan browser menggambar ulang UI saat generasi panjang.
      if (step % 2 === 1) await new Promise((resolve) => setTimeout(resolve, 0));
    }

    return { ids: generated, text: this.tokenizer.decode(generated) };
  }
}

export function finishAnswer(text) {
  return text.split("\n", 1)[0].replace(/\s+/g, " ").trim();
}

export async function loadModel(modelUrl, vocabUrl, configUrl) {
  const [modelResponse, vocabResponse, configResponse] = await Promise.all([
    fetch(modelUrl),
    fetch(vocabUrl),
    fetch(configUrl),
  ]);
  if (!modelResponse.ok || !vocabResponse.ok || !configResponse.ok) {
    throw new Error("Gagal mengunduh model. Cek koneksi lalu muat ulang halaman.");
  }
  const [modelBuffer, vocab, config] = await Promise.all([
    modelResponse.arrayBuffer(),
    vocabResponse.json(),
    configResponse.json(),
  ]);
  const tokenizer = new Tokenizer(vocab);
  const tensors = parseSafetensors(modelBuffer);
  return new FozanModel(tensors, config, tokenizer);
}
