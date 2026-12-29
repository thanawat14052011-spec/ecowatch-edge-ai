import { DEFAULT_CONFIDENCE_THRESHOLD, MODEL_INPUT_SIZE, SPECIES_CATALOG } from './species-config.js';
import { extractCanvasRGBA, preprocessRGBA } from './preprocess.js';
import { interpretLogits } from './postprocess.js';

const ORT_CDN_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const DEFAULT_MODEL_URL = './models/model_int8.onnx';
const DEFAULT_META_URL = './models/model_meta.json';

export class EdgeOnnxRunner {
  constructor() {
    this.session = null;
    this.executionProvider = 'unloaded';
    this.meta = null;
    this.loadTimeMs = null;
    this.lastInferenceMs = null;
    this.inferenceHistoryMs = [];
    this.modelBytes = null;
  }

  get isReady() {
    return this.session !== null;
  }

  _configureOrt() {
    const ort = globalThis.ort;
    if (!ort) {
      throw new Error(
        'ONNX Runtime Web (window.ort) is not loaded. Connect to the internet once so the PWA Service Worker can cache it.'
      );
    }
    ort.env.wasm.wasmPaths = ORT_CDN_DIST;
    // SharedArrayBuffer multi-threading requires COOP/COEP headers; fall back to 1 thread safely.
    ort.env.wasm.numThreads = globalThis.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 2)
      : 1;
    ort.env.wasm.simd = true;
    return ort;
  }

  async _createSessionFromBytes(bytes) {
    const ort = this._configureOrt();
    const providersToTry = [];
    if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
      providersToTry.push('webgpu');
    }
    providersToTry.push('wasm');

    let lastErr = null;
    for (const ep of providersToTry) {
      try {
        const t0 = performance.now();
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        this.loadTimeMs = Number((performance.now() - t0).toFixed(1));
        this.session = session;
        this.executionProvider = ep;
        this.modelBytes = bytes.byteLength;
        return { executionProvider: ep, loadTimeMs: this.loadTimeMs, modelBytes: bytes.byteLength };
      } catch (err) {
        lastErr = err;
      }
    }
    throw new Error(`Failed to initialize ONNX session: ${lastErr?.message || lastErr}`);
  }

  async tryLoadBundledModel(modelUrl = DEFAULT_MODEL_URL, metaUrl = DEFAULT_META_URL) {
    // Load metadata first (if present)
    let meta = null;
    try {
      const metaRes = await fetch(metaUrl, { cache: 'no-cache' });
      if (metaRes.ok) {
        meta = await metaRes.json();
      }
    } catch {
      meta = null;
    }

    const res = await fetch(modelUrl);
    if (!res.ok) {
      return {
        loaded: false,
        reason: 'missing_model_file',
        message: `ไม่พบไฟล์โมเดลที่ ${modelUrl} (HTTP ${res.status}) — กรุณารัน Colab notebook เพื่อสร้าง model_int8.onnx แล้ววางในโฟลเดอร์ web/models/ หรือเลือกไฟล์ .onnx จากเครื่องด้านล่าง`,
      };
    }

    const buf = new Uint8Array(await res.arrayBuffer());
    if (buf.byteLength < 64) {
      return {
        loaded: false,
        reason: 'invalid_model_file',
        message: 'ไฟล์โมเดลมีขนาดเล็กผิดปกติ (< 64 bytes) กรุณาตรวจสอบไฟล์ที่ส่งออกจาก Colab',
      };
    }

    this.meta = this._normalizeMeta(meta, modelUrl);
    const info = await this._createSessionFromBytes(buf);
    return { loaded: true, ...info, meta: this.meta };
  }

  async loadFromFile(onnxFile, metaFile = null) {
    if (!onnxFile) throw new Error('กรุณาเลือกไฟล์ .onnx');
    let meta = null;
    if (metaFile) {
      meta = JSON.parse(await metaFile.text());
    }
    const buf = new Uint8Array(await onnxFile.arrayBuffer());
    this.meta = this._normalizeMeta(meta, onnxFile.name);
    const info = await this._createSessionFromBytes(buf);
    return { loaded: true, ...info, meta: this.meta };
  }

  _normalizeMeta(rawMeta, sourceName) {
    const defaultLabels = SPECIES_CATALOG.map((s) => s.id);
    return {
      modelName: rawMeta?.modelName || sourceName || 'custom.onnx',
      architecture: rawMeta?.architecture || 'unspecified',
      quantization: rawMeta?.quantization || 'unspecified',
      inputSize: Number(rawMeta?.inputSize) || MODEL_INPUT_SIZE,
      labels: Array.isArray(rawMeta?.labels) && rawMeta.labels.length > 0 ? rawMeta.labels : defaultLabels,
      confidenceThreshold:
        Number.isFinite(Number(rawMeta?.confidenceThreshold))
          ? Number(rawMeta.confidenceThreshold)
          : DEFAULT_CONFIDENCE_THRESHOLD,
      trainedAt: rawMeta?.trainedAt || null,
      benchmark: rawMeta?.benchmark || null,
    };
  }

  async predictElement(sourceElement) {
    if (!this.isReady) {
      throw new Error('Model is not loaded yet.');
    }
    const ort = this._configureOrt();
    const inputSize = this.meta?.inputSize || MODEL_INPUT_SIZE;

    const { rgba, width, height } = extractCanvasRGBA(sourceElement, inputSize);
    const { data, dims } = preprocessRGBA(rgba, width, height, inputSize);

    const inputName = this.session.inputNames[0];
    const outputName = this.session.outputNames[0];
    const tensor = new ort.Tensor('float32', data, dims);

    const t0 = performance.now();
    const outputs = await this.session.run({ [inputName]: tensor });
    const latencyMs = Number((performance.now() - t0).toFixed(1));

    this.lastInferenceMs = latencyMs;
    this.inferenceHistoryMs.push(latencyMs);
    if (this.inferenceHistoryMs.length > 30) this.inferenceHistoryMs.shift();

    const logits = outputs[outputName].data;
    const labels = this.meta?.labels || SPECIES_CATALOG.map((s) => s.id);
    const threshold = this.meta?.confidenceThreshold ?? DEFAULT_CONFIDENCE_THRESHOLD;

    if (logits.length !== labels.length) {
      throw new Error(
        `ขนาดเอาต์พุตของโมเดล (${logits.length} คลาส) ไม่ตรงกับจำนวน labels (${labels.length} คลาส) กรุณาโหลด model_meta.json ให้ตรงรุ่น`
      );
    }

    const result = interpretLogits(logits, { labels, threshold, topK: 3 });
    return {
      ...result,
      latencyMs,
      executionProvider: this.executionProvider,
      avgLatencyMs: Number(
        (
          this.inferenceHistoryMs.reduce((acc, v) => acc + v, 0) /
          this.inferenceHistoryMs.length
        ).toFixed(1)
      ),
    };
  }
}
