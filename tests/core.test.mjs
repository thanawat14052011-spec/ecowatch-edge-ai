import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  CATEGORIES,
  DEFAULT_CONFIDENCE_THRESHOLD,
  IMAGENET_MEAN,
  IMAGENET_STD,
  MODEL_INPUT_SIZE,
  SPECIES_CATALOG,
} from '../web/js/species-config.js';
import { compareCloudAndEdge } from '../web/js/cost.js';
import { preprocessRGBA } from '../web/js/preprocess.js';
import { interpretLogits, softmax } from '../web/js/postprocess.js';
import { buildCSV, buildGeoJSON, createSightingRecord, validateCoordinates } from '../web/js/storage.js';
import { createStaticServer } from '../server.mjs';

const read = (file) => fs.readFile(new URL(`../${file}`, import.meta.url), 'utf8');

/** Model output that strongly favours one species. */
const logitsFor = (id) => SPECIES_CATALOG.map((s) => (s.id === id ? 8 : 0));

test('every species has a category, marks to check, and a credited photo', async () => {
  assert.equal(new Set(SPECIES_CATALOG.map((s) => s.id)).size, SPECIES_CATALOG.length);
  for (const s of SPECIES_CATALOG) {
    assert.ok(s.category in CATEGORIES, s.id);
    assert.ok(s.marks.length > 0, s.id);
    assert.ok(s.photo.license === 'CC0' || s.photo.credit, `${s.id}: a CC BY photo must name its author`);
    await fs.access(new URL(`../web/img/species/${s.id}.jpg`, import.meta.url));
  }
});

test('the training script and the web app use the same classes in the same order', async () => {
  const script = await read('colab/train_and_quantize.py');
  const trained = [...script.matchAll(/\{"id": "(\w+)", "taxon_id": (\d+), "sci": "([^"]+)"\}/g)].map((m) => m.slice(1));
  const shown = SPECIES_CATALOG.map((s) => [s.id, String(s.taxonId), s.scientificName]);
  assert.deepEqual(trained, shown);
});

test('preprocessRGBA produces an ImageNet-normalized NCHW array of the centre square', () => {
  // 4x2 image: the centre 2x2 square is (255, 128, 0), the columns outside it are white
  const width = 4;
  const height = 2;
  const rgba = new Uint8ClampedArray(width * height * 4).fill(255);
  for (let i = 0; i < width * height; i++) {
    if (i % width === 1 || i % width === 2) rgba.set([255, 128, 0, 255], i * 4);
  }

  const { data, dims } = preprocessRGBA(rgba, width, height);
  assert.deepEqual(dims, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);

  const stride = MODEL_INPUT_SIZE ** 2;
  [1, 128 / 255, 0].forEach((value, channel) => {
    const expected = (value - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel];
    const plane = data.subarray(channel * stride, (channel + 1) * stride);
    assert.ok(plane.every((v) => Math.abs(v - expected) < 1e-5));
  });
  assert.throws(() => preprocessRGBA(new Uint8Array(4), 10, 10), RangeError);
});

test('softmax is stable for large logits and rejects NaN/Infinity', () => {
  const probs = softmax([1000, 1001, 999]);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(probs[1] > probs[0] && probs[0] > probs[2]);
  assert.throws(() => softmax([0, Number.NaN, 1]), RangeError);
  assert.throws(() => softmax([Number.POSITIVE_INFINITY, 0]), RangeError);
});

test('results carry the category of the species, or "uncertain" below the threshold', () => {
  assert.equal(interpretLogits(logitsFor('blackchin_tilapia')).status, 'invasive');
  assert.equal(interpretLogits(logitsFor('sacred_lotus')).status, 'native');

  // A Nile tilapia must not raise an alarm, and must not be called native either.
  const nile = interpretLogits(logitsFor('nile_tilapia'));
  assert.equal(nile.top.id, 'nile_tilapia');
  assert.equal(nile.status, 'lookalike');

  const unsure = interpretLogits(SPECIES_CATALOG.map((_, i) => 0.2 - i * 0.01));
  assert.equal(unsure.status, 'uncertain');
  assert.ok(unsure.top.probability < DEFAULT_CONFIDENCE_THRESHOLD);

  assert.throws(() => interpretLogits([1, 2, 3]), RangeError);
  assert.throws(() => interpretLogits([1, 2], { labels: ['sacred_lotus', 'not_a_species'] }), RangeError);
});

test('empty coordinates are rejected instead of being saved as 0, 0', () => {
  assert.equal(validateCoordinates('13.7563', '100.5018'), true);
  assert.equal(validateCoordinates(0, 0), true);
  for (const empty of ['', ' ', null, undefined, Number.NaN, 'abc']) {
    assert.equal(validateCoordinates(empty, 100.5), false);
    assert.equal(validateCoordinates(13.7, empty), false);
  }
  assert.equal(validateCoordinates(95, 100), false);
  assert.throws(() => createSightingRecord({ speciesId: 'x', confidence: 0.9, lat: '', lng: '' }), RangeError);
});

test('sightings export as GeoJSON and as CSV that Excel can read', () => {
  const record = createSightingRecord({
    speciesId: 'water_hyacinth',
    nameTh: 'ผักตบชวา',
    nameEn: 'Water hyacinth',
    scientificName: 'Pontederia crassipes',
    status: 'invasive',
    confidence: 0.91234,
    lat: '13.7563',
    lng: '100.5018',
    latencyMs: 84.3,
    executionProvider: 'wasm',
    note: 'คลองแสนแสบ, หนาแน่นมาก',
  });

  const geojson = buildGeoJSON([record]);
  assert.equal(geojson.type, 'FeatureCollection');
  assert.deepEqual(geojson.features[0].geometry.coordinates, [100.5018, 13.7563]);

  const csv = buildCSV([record]);
  assert.ok(csv.startsWith('\uFEFFid,'), 'Excel needs the byte-order mark to show Thai text');
  assert.equal(csv.split('\n').length, 2);
  assert.ok(csv.includes('"คลองแสนแสบ, หนาแน่นมาก"'));
});

test('cost comparison counts the free tier, the app download and the phone itself', () => {
  const typical = compareCloudAndEdge({ monthlyUsers: 1000, scansPerUser: 20 });
  assert.equal(typical.scansPerMonth, 20000);
  assert.equal(typical.cloudUsd, 19 * 1.5 * 12); // the first 1,000 photos of a month are free
  assert.ok(typical.edgeKwh > 0);
  assert.ok(typical.savedKgCo2 > 0);

  assert.equal(compareCloudAndEdge({ monthlyUsers: 50, scansPerUser: 10 }).cloudUsd, 0);

  // One photo a month does not make up for downloading the app, and the result must say so.
  assert.ok(compareCloudAndEdge({ monthlyUsers: 1000, scansPerUser: 1 }).savedKgCo2 < 0);
});

test('the service worker lists every file in web/, so that offline use is complete', async () => {
  const sw = await read('web/sw.js');
  const list = (name) => [...sw.match(new RegExp(`const ${name} = \\[(.*?)\\]`, 's'))[1].matchAll(/'([^']+)'/g)].map((m) => m[1]);

  const webDir = fileURLToPath(new URL('../web/', import.meta.url));
  const entries = await fs.readdir(webDir, { recursive: true, withFileTypes: true });
  const present = entries
    .filter((e) => e.isFile())
    .map((e) => './' + path.relative(webDir, path.join(e.parentPath, e.name)).split(path.sep).join('/'))
    .filter((f) => !/\/(\.nojekyll|sw\.js|OFL\.txt|LICENSE\.txt)$/.test(f) && !f.startsWith('./models/'));
  assert.deepEqual(list('APP_FILES').filter((f) => f !== './').sort(), present.sort());

  // Without this step in the workflow, people who already have the site never get updates.
  assert.match(await read('.github/workflows/deploy-pages.yml'), /s\/__BUILD__\//);

  // Every CDN file a page asks for must be cached too.
  const pages = (await read('web/index.html')) + (await read('web/project.html'));
  const cdn = list('CDN_FILES');
  for (const [url] of pages.matchAll(/https:\/\/cdn\.jsdelivr\.net[^"]+/g)) assert.ok(cdn.includes(url), url);
});

test('an uploaded model matches its metadata', async (t) => {
  const { createHash } = await import('node:crypto');
  const file = (name) => fs.readFile(new URL(`../web/models/${name}`, import.meta.url)).catch(() => null);
  const [model, meta] = [await file('model_int8.onnx'), await file('model_meta.json')];
  if (!model && !meta) return t.skip('no model uploaded yet');

  assert.ok(model && meta, 'upload model_int8.onnx and model_meta.json together');
  const { labels, modelSha256 } = JSON.parse(meta);
  assert.deepEqual(labels, SPECIES_CATALOG.map((s) => s.id));
  assert.equal(createHash('sha256').update(model).digest('hex'), modelSha256);
});

test('the dev server serves the site and stamps the service worker', async () => {
  const server = createStaticServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${server.address().port}`;

  try {
    const home = await fetch(`${base}/`);
    assert.equal(home.status, 200);
    assert.match(home.headers.get('content-type'), /text\/html/);

    const manifest = await fetch(`${base}/manifest.webmanifest`);
    assert.match(manifest.headers.get('content-type'), /application\/manifest\+json/);
    for (const { src } of (await manifest.json()).icons) {
      assert.equal((await fetch(`${base}/${src}`)).status, 200, src);
    }

    const sw = await fetch(`${base}/sw.js`);
    assert.match(sw.headers.get('cache-control'), /no-cache/);
    assert.match(await sw.text(), /const BUILD = 'dev-[\d.]+'/);

    assert.equal((await fetch(`${base}/missing.html`)).status, 404);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
