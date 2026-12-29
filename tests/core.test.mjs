import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  IMAGENET_MEAN,
  IMAGENET_STD,
  MODEL_INPUT_SIZE,
  SPECIES_CATALOG,
} from '../web/js/species-config.js';
import { preprocessRGBA } from '../web/js/preprocess.js';
import { estimateCloudVsEdge, interpretLogits, softmax } from '../web/js/postprocess.js';
import { buildCSV, buildGeoJSON, createSightingRecord, validateCoordinates } from '../web/js/storage.js';
import { createStaticServer } from '../server.mjs';

test('species-config defines 6 valid classes with positive iNaturalist taxon IDs', () => {
  assert.equal(SPECIES_CATALOG.length, 6);
  const ids = new Set();
  for (const s of SPECIES_CATALOG) {
    assert.ok(s.id && !ids.has(s.id));
    ids.add(s.id);
    assert.ok(Number.isInteger(s.taxonId) && s.taxonId > 0);
    assert.ok(s.nameTh.length > 0 && s.scientificName.length > 0);
  }
  const invasiveCount = SPECIES_CATALOG.filter((s) => s.isInvasive).length;
  const nativeCount = SPECIES_CATALOG.filter((s) => !s.isInvasive).length;
  assert.equal(invasiveCount, 4);
  assert.equal(nativeCount, 2);
});

test('preprocessRGBA produces exact NCHW Float32Array with ImageNet normalization', () => {
  // 4x2 rectangular image filled with RGB (255, 128, 0)
  const w = 4;
  const h = 2;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 255;
    rgba[i * 4 + 1] = 128;
    rgba[i * 4 + 2] = 0;
    rgba[i * 4 + 3] = 255;
  }

  const { data, dims } = preprocessRGBA(rgba, w, h, MODEL_INPUT_SIZE);
  assert.deepEqual(dims, [1, 3, 224, 224]);
  assert.equal(data.length, 3 * 224 * 224);

  const stride = 224 * 224;
  const expectedR = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
  const expectedG = (128 / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
  const expectedB = (0.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];

  assert.ok(Math.abs(data[0] - expectedR) < 1e-5);
  assert.ok(Math.abs(data[stride] - expectedG) < 1e-5);
  assert.ok(Math.abs(data[2 * stride] - expectedB) < 1e-5);
  assert.throws(() => preprocessRGBA(new Uint8Array(4), 10, 10), RangeError);
});

test('softmax handles large logits stably and rejects NaN/Infinity', () => {
  const probs = softmax([1000, 1001, 999]);
  const sum = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-9);
  assert.ok(probs[1] > probs[0] && probs[0] > probs[2]);
  assert.throws(() => softmax([0, Number.NaN, 1]), RangeError);
  assert.throws(() => softmax([Number.POSITIVE_INFINITY, 0]), RangeError);
});

test('interpretLogits applies confidence threshold gating properly', () => {
  // High confidence class 0 (blackchin_tilapia -> invasive)
  const high = interpretLogits([6.0, 0.1, 0.0, -1.0, -1.0, -1.0]);
  assert.equal(high.top.id, 'blackchin_tilapia');
  assert.equal(high.isConfident, true);
  assert.equal(high.status, 'invasive');
  assert.equal(high.topK.length, 3);

  // Near-uniform logits -> uncertain (< DEFAULT_CONFIDENCE_THRESHOLD)
  const low = interpretLogits([0.2, 0.15, 0.1, 0.05, 0.0, 0.0]);
  assert.equal(low.isConfident, false);
  assert.equal(low.status, 'uncertain');
  assert.ok(low.top.probability < DEFAULT_CONFIDENCE_THRESHOLD);

  // High confidence native class 4 (sacred_lotus -> native)
  const native = interpretLogits([-2, -2, -2, -2, 6.0, -2]);
  assert.equal(native.status, 'native');
  assert.equal(native.isConfident, true);
});

test('storage helpers validate coordinates and export valid GeoJSON and CSV', () => {
  assert.equal(validateCoordinates(13.7563, 100.5018), true);
  assert.equal(validateCoordinates(95, 100), false);
  assert.equal(validateCoordinates(Number.NaN, 100), false);

  const rec = createSightingRecord({
    speciesId: 'water_hyacinth',
    nameTh: 'ผักตบชวา',
    nameEn: 'Water Hyacinth',
    scientificName: 'Pontederia crassipes',
    status: 'invasive',
    confidence: 0.91234,
    lat: 13.7563,
    lng: 100.5018,
    latencyMs: 84.3,
    executionProvider: 'wasm',
    note: 'คลองแสนแสบ, หนาแน่นมาก',
  });

  const gj = buildGeoJSON([rec]);
  assert.equal(gj.type, 'FeatureCollection');
  assert.equal(gj.features.length, 1);
  assert.deepEqual(gj.features[0].geometry.coordinates, [100.5018, 13.7563]);

  const csv = buildCSV([rec]);
  const lines = csv.split('\n');
  assert.equal(lines.length, 2);
  assert.ok(lines[1].includes('"คลองแสนแสบ, หนาแน่นมาก"'));
});

test('estimateCloudVsEdge computes zero edge server cost and positive CO2 savings', () => {
  const est = estimateCloudVsEdge({ monthlyUsers: 1000, scansPerUser: 20 });
  assert.equal(est.totalMonthlyScans, 20000);
  assert.equal(est.cloudMonthlyCostUsd, 30);
  assert.equal(est.edgeMonthlyCostUsd, 0);
  assert.ok(est.co2SavedKgMonthly > 0);
});

test('static dev server serves PWA shell and manifest with valid MIME types', async () => {
  const server = createStaticServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const base = `http://127.0.0.1:${port}`;

  try {
    const rHtml = await fetch(`${base}/`);
    assert.equal(rHtml.status, 200);
    assert.match(rHtml.headers.get('content-type') || '', /text\/html/);

    const rMan = await fetch(`${base}/manifest.webmanifest`);
    assert.equal(rMan.status, 200);
    assert.match(rMan.headers.get('content-type') || '', /application\/manifest\+json/);
    const man = await rMan.json();
    assert.equal(man.display, 'standalone');

    const rSw = await fetch(`${base}/sw.js`);
    assert.equal(rSw.status, 200);
    assert.match(rSw.headers.get('cache-control') || '', /no-cache/);

    const rMiss = await fetch(`${base}/models/model_int8.onnx`);
    assert.equal(rMiss.status, 404);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
