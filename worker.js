import { pipeline, env, TextStreamer } from
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2";

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;

// 応答の長さ（maxNew）と、参照する直前の会話の量（hist）
const PRESETS = {
  slim:   { maxNew: 40,  hist: 2 },
  normal: { maxNew: 96,  hist: 4 },
  pro:    { maxNew: 160, hist: 6 },
  max:    { maxNew: 256, hist: 8 },
};

let generator = null;

// ChatML 形式のプロンプトを自分で組み立てる（tokenizer の chat_template に依存しない）
function buildPrompt(messages) {
  let s = "";
  for (const m of messages) {
    s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
  }
  s += "<|im_start|>assistant\n";
  return s;
}

self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "load") load(d);
  else if (d.type === "generate") generate(d);
};

async function load({ repo, device, threads }) {
  // GPU が使えなければ CPU に切り替えて再試行する
  const order = device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  const n = Number.isFinite(threads) ? Math.floor(threads) : 1;
  env.backends.onnx.wasm.numThreads = Math.max(1, Math.min(n, 8));

  let lastError = null;
  let lastSent = 0;
  for (const dev of order) {
    try {
      generator = await pipeline("text-generation", repo, {
        device: dev,
        dtype: "q4",
        model_file_name: "decoder_model_merged",   // → onnx/decoder_model_merged_q4.onnx
        progress_callback: (p) => {
          if (p.status !== "progress") return;
          const now = performance.now();
          if (now - lastSent < 250) return;        // 送りすぎない
          lastSent = now;
          self.postMessage({ type: "progress", file: (p.file || "").split("/").pop(), pct: Math.round(p.progress ?? 0) });
        },
      });
      self.postMessage({ type: "ready", device: dev, fellBack: dev !== order[0] });
      return;
    } catch (err) {
      generator = null;
      lastError = err;
    }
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
    const streamer = new TextStreamer(generator.tokenizer, {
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
