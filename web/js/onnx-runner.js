import { MODEL_INPUT_SIZE, getSpeciesById } from './species-config.js';
import { extractCanvasRGBA, preprocessRGBA } from './preprocess.js';
import { interpretLogits } from './postprocess.js';

const ORT_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const MODEL_URL = './models/model_int8.onnx';
const META_URL = './models/model_meta.json';

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Runs the INT8 model on the CPU through WebAssembly.
 *
 * WebGPU is left out on purpose. Tested on a phone (Adreno 7xx, MobileNetV3-Small, 2026-12-30):
 * a model with INT8 activations loads on WebGPU but every run then fails, and one with INT8
 * weights only is about as fast on either (156 ms WebGPU, 177 ms WebAssembly).
 */
export class EdgeOnnxRunner {
  session = null;
  meta = null;
  modelBytes = null;
  loadTimeMs = null;

  /** Loads the model shipped with the site. Returns false when none has been uploaded yet. */
  async loadBundled() {
    const [metaRes, modelRes] = await Promise.all([fetch(META_URL), fetch(MODEL_URL)]);
    if (metaRes.status === 404 && modelRes.status === 404) return false;
    if (!metaRes.ok) throw new Error(`โหลด model_meta.json ไม่ได้ (HTTP ${metaRes.status})`);
    if (!modelRes.ok) throw new Error(`โหลด model_int8.onnx ไม่ได้ (HTTP ${modelRes.status})`);
    await this.load(new Uint8Array(await modelRes.arrayBuffer()), await metaRes.json());
    return true;
  }

  async load(bytes, meta) {
    if (!Array.isArray(meta?.labels) || meta.labels.length === 0) {
      throw new Error('model_meta.json ไม่มีรายชื่อคลาส (labels)');
    }
    const unknown = meta.labels.filter((id) => !getSpeciesById(id));
    if (unknown.length > 0) {
      throw new Error(`คลาส ${unknown.join(', ')} ไม่มีใน species-config.js`);
    }
    if (meta.modelSha256 && meta.modelSha256 !== (await sha256Hex(bytes))) {
      throw new Error('model_int8.onnx กับ model_meta.json ไม่ได้มาจากการเทรนรอบเดียวกัน');
    }

    const { ort } = globalThis;
    if (!ort) throw new Error('โหลด ONNX Runtime ไม่ได้ ตรวจสอบอินเทอร์เน็ตแล้วเปิดหน้านี้ใหม่');
    ort.env.wasm.wasmPaths = ORT_DIST;
    ort.env.wasm.numThreads = 1; // more threads need COOP/COEP headers, which GitHub Pages cannot send

    const start = performance.now();
    this.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    this.meta = meta;
    this.modelBytes = bytes.byteLength;
    // The first run is several times slower than the rest, so do it now and not on the user's photo.
    await this.#run(new Float32Array(3 * this.inputSize ** 2));
    this.loadTimeMs = performance.now() - start;
  }

  get inputSize() {
    return this.meta?.inputSize ?? MODEL_INPUT_SIZE;
  }

  async #run(data) {
    const { ort } = globalThis;
    const input = new ort.Tensor('float32', data, [1, 3, this.inputSize, this.inputSize]);
    const start = performance.now();
    const outputs = await this.session.run({ [this.session.inputNames[0]]: input });
    const latencyMs = performance.now() - start;
    return { logits: outputs[this.session.outputNames[0]].data, latencyMs };
  }

  /** Classifies the centre square of a canvas, image or video element. */
  async predict(source) {
    const { rgba, width, height } = extractCanvasRGBA(source, this.inputSize);
    const { data } = preprocessRGBA(rgba, width, height, this.inputSize);
    const { logits, latencyMs } = await this.#run(data);
    const { labels, confidenceThreshold: threshold } = this.meta;
    return { ...interpretLogits(logits, { labels, threshold }), latencyMs, executionProvider: 'wasm' };
  }

  /** Median model time on this device, in ms. */
  async measureSpeed(runs = 20) {
    const data = Float32Array.from({ length: 3 * this.inputSize ** 2 }, () => Math.random() * 2 - 1);
    const times = [];
    for (let i = 0; i < runs; i++) times.push((await this.#run(data)).latencyMs);
    times.sort((a, b) => a - b);
    return times[runs >> 1];
  }
}
