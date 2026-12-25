// senninai service worker
// - アプリ本体（同一オリジン）: ネットワーク優先、失敗時はキャッシュ（オフラインでも起動）
// - 推論ライブラリ（cdn.jsdelivr.net）: 一度取得したらキャッシュ優先
// - モデルファイル（huggingface.co）: 保存済みならそれを返す（新規取得はアプリ側に任せる）

const SHELL_VERSION = "v4";
const SHELL = `senninai-shell-${SHELL_VERSION}`;
const CDN = "senninai-cdn-v1";
const MODEL_CACHE = "transformers-cache";

const SHELL_URLS = [
  "./",
  "./index.html",
  "./worker.js",
  "./manifest.webmanifest",
  "./icon-192.png",
  "./icon-512.png",
  "./apple-touch-icon.png",
];

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(SHELL).then((c) => c.addAll(SHELL_URLS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith("senninai-shell-") && key !== SHELL) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);

  if (url.origin === self.location.origin) {
    e.respondWith(networkFirst(req));
  } else if (url.hostname === "cdn.jsdelivr.net") {
    e.respondWith(cacheFirst(req, CDN));
  } else if (url.hostname === "huggingface.co") {
    e.respondWith(modelFromCache(req));
  }
});

async function networkFirst(req) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(req);
    if (res.ok) cache.put(req, res.clone());
    return res;
  } catch {
    const hit = await caches.match(req, { ignoreSearch: true });
    if (hit) return hit;
    if (req.mode === "navigate") {
      const page = await cache.match("./index.html");
      if (page) return page;
    }
    return Response.error();
  }
}

async function cacheFirst(req, name) {
  const hit = await caches.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) {
    const cache = await caches.open(name);
    cache.put(req, res.clone());
  }
  return res;
}

async function modelFromCache(req) {
  // 保存済みのモデルがあればそれを使う（オフライン推論の要）
  const cache = await caches.open(MODEL_CACHE);
  const hit = await cache.match(req);
  if (hit) return hit;
  return fetch(req);
}
