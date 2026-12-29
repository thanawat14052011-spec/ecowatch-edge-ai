// GitHub Actions replaces __BUILD__ with an ID that changes whenever a file in web/ changes
// (server.mjs does the same locally). A new ID is what tells browsers that already have the
// site to download it again; without it they would keep the old pages and model forever.
const BUILD = '__BUILD__';

// The prefix matters: every GitHub Pages site of one account shares the same cache storage.
const APP_CACHE = `ecowatch-app-${BUILD}`;
const CDN_CACHE = 'ecowatch-cdn';
const TILE_CACHE = 'ecowatch-tiles';
const MAX_TILES = 500;

// tests/core.test.mjs checks that no file in web/ is missing from this list.
const APP_FILES = [
  './',
  './index.html',
  './project.html',
  './manifest.webmanifest',
  './css/styles.css',
  './fonts/sarabun-latin-400.woff2',
  './fonts/sarabun-latin-400i.woff2',
  './fonts/sarabun-latin-600.woff2',
  './fonts/sarabun-latin-700.woff2',
  './fonts/sarabun-thai-400.woff2',
  './fonts/sarabun-thai-600.woff2',
  './fonts/sarabun-thai-700.woff2',
  './icons/icon.svg',
  './icons/icon-180.png',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-maskable-512.png',
  './icons/ui.svg',
  './img/species/blackchin_tilapia.jpg',
  './img/species/giant_sensitive_plant.jpg',
  './img/species/golden_apple_snail.jpg',
  './img/species/nile_tilapia.jpg',
  './img/species/sacred_lotus.jpg',
  './img/species/sensitive_plant.jpg',
  './img/species/water_hyacinth.jpg',
  './img/species/water_spinach.jpg',
  './js/app.js',
  './js/cost.js',
  './js/dom.js',
  './js/onnx-runner.js',
  './js/postprocess.js',
  './js/preprocess.js',
  './js/project.js',
  './js/species-config.js',
  './js/storage.js',
];
const MODEL_FILES = ['./models/model_int8.onnx', './models/model_meta.json'];

// The version number is part of each URL, so these never change and survive app updates.
const CDN_FILES = [
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.js',
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort-wasm-simd-threaded.mjs',
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort-wasm-simd-threaded.wasm',
  'https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js',
  'https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css',
];

// If any download fails the whole install fails and is tried again on the next visit,
// so an active service worker always means the app really does work offline.
async function install() {
  const app = await caches.open(APP_CACHE);
  await app.addAll(APP_FILES.map((url) => new Request(url, { cache: 'no-cache' })));
  for (const url of MODEL_FILES) {
    const response = await fetch(url, { cache: 'no-cache' });
    if (response.ok) await app.put(url, response);
    else if (response.status !== 404) throw new Error(`${url}: HTTP ${response.status}`); // 404: no model yet
  }

  const cdn = await caches.open(CDN_CACHE);
  const cached = (await cdn.keys()).map((request) => request.url);
  await cdn.addAll(CDN_FILES.filter((url) => !cached.includes(url)));

  // The first release of this site has no "new version" button, so take over from it directly.
  if (await caches.has('ecowatch-edge-ai-v1')) self.skipWaiting();
}

async function activate() {
  const current = [APP_CACHE, CDN_CACHE, TILE_CACHE];
  for (const name of await caches.keys()) {
    if (name.startsWith('ecowatch-') && !current.includes(name)) await caches.delete(name);
  }
  const cdn = await caches.open(CDN_CACHE);
  for (const request of await cdn.keys()) {
    if (!CDN_FILES.includes(request.url)) await cdn.delete(request);
  }
  await self.clients.claim();
}

async function cacheFirst(cacheName, request) {
  const cache = await caches.open(cacheName);
  return (await cache.match(request, { ignoreSearch: true })) ?? fetch(request);
}

/** Map tiles the user has looked at stay available offline. OpenStreetMap forbids fetching any others ahead. */
async function mapTile(event) {
  const cache = await caches.open(TILE_CACHE);
  const cached = await cache.match(event.request);
  const fresh = fetch(event.request).then(async (response) => {
    if (response.ok) {
      await cache.put(event.request, response.clone());
      const oldest = (await cache.keys()).slice(0, -MAX_TILES);
      await Promise.all(oldest.map((request) => cache.delete(request)));
    }
    return response;
  });
  if (!cached) return fresh;
  event.waitUntil(fresh.catch(() => {}));
  return cached;
}

self.addEventListener('install', (event) => event.waitUntil(install()));
self.addEventListener('activate', (event) => event.waitUntil(activate()));
self.addEventListener('message', (event) => {
  if (event.data === 'activate') self.skipWaiting();
});
self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const { origin, hostname } = new URL(event.request.url);
  if (origin === self.location.origin) event.respondWith(cacheFirst(APP_CACHE, event.request));
  else if (hostname === 'cdn.jsdelivr.net') event.respondWith(cacheFirst(CDN_CACHE, event.request));
  else if (hostname === 'tile.openstreetmap.org') event.respondWith(mapTile(event));
});
