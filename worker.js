// 推論ワーカー。モデルごとに使うライブラリ版（libKey）を切り替える。
const LIBS = {
  v3: "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2",
  v4: "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2",
};

// 応答の長さ（maxNew）と、参照する直前の会話の量（hist）
const PRESETS = {
  slim:   { maxNew: 40,  hist: 2 },
  normal: { maxNew: 96,  hist: 4 },
  pro:    { maxNew: 160, hist: 6 },
  max:    { maxNew: 256, hist: 8 },
};

let lib = null;
let libKey = null;
let generator = null;
let promptOpts = { emptyThink: false };

async function getLib(key) {
  if (libKey !== key) {
    lib = await import(LIBS[key]);
    libKey = key;
    lib.env.allowLocalModels = false;
    lib.env.allowRemoteModels = true;
    lib.env.useBrowserCache = true;
  }
  return lib;
}

// ChatML 形式のプロンプトを自分で組み立てる（tokenizer の chat_template に依存しない）
// emptyThink: Qwen3 の思考モードを切り、直接答えさせる
function buildPrompt(messages) {
  let s = "";
  for (const m of messages) {
    s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
  }
  s += "<|im_start|>assistant\n";
  if (promptOpts.emptyThink) s += "<think>\n\n</think>\n\n";
  return s;
}

self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "load") load(d);
  else if (d.type === "generate") generate(d);
};

async function load({ repo, device, threads, libKey: key, dtype, modelFile, emptyThink }) {
  promptOpts = { emptyThink: !!emptyThink };
  // GPU が使えなければ CPU に切り替えて再試行する
  const order = device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  let lastError = null;
  let lastSent = 0;

  try {
    const L = await getLib(key);
    const n = Number.isFinite(threads) ? Math.floor(threads) : 1;
    L.env.backends.onnx.wasm.numThreads = Math.max(1, Math.min(n, 8));

    for (const dev of order) {
      try {
        const options = {
          device: dev,
          dtype,
          progress_callback: (p) => {
            if (p.status !== "progress") return;
            const now = performance.now();
            if (now - lastSent < 250) return;   // 送りすぎない
            lastSent = now;
            self.postMessage({ type: "progress", file: (p.file || "").split("/").pop(), pct: Math.round(p.progress ?? 0) });
          },
        };
        if (modelFile) options.model_file_name = modelFile;   // s1 normal のみ
        generator = await L.pipeline("text-generation", repo, options);
        self.postMessage({ type: "ready", device: dev, fellBack: dev !== order[0] });
        return;
      } catch (err) {
        generator = null;
        lastError = err;
      }
    }
  } catch (err) {
    lastError = err;
  }
  self.postMessage({ type: "error", phase: "load", message: String(lastError?.message ?? lastError) });
}

async function generate({ id, messages, mode }) {
  if (!generator) {
    self.postMessage({ type: "error", id, message: "モデルが読み込まれていません" });
    return;
  }
  const preset = PRESETS[mode] ?? PRESETS.normal;
  const system = messages[0];
  const turns = messages.slice(1).slice(-preset.hist);
  const prompt = buildPrompt([system, ...turns]);

  try {
    const L = await getLib(libKey);
    const streamer = new L.TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (text) => self.postMessage({ type: "token", id, text }),
    });
    // 文字列のプロンプトを直接渡す（apply_chat_template は呼ばない）
    await generator(prompt, {
      max_new_tokens: preset.maxNew,
      do_sample: false,
      repetition_penalty: 1.1,
      streamer,
    });
    self.postMessage({ type: "done", id });
  } catch (err) {
    self.postMessage({ type: "error", id, message: String(err?.message ?? err) });
  }
}
