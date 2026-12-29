import { DEFAULT_CONFIDENCE_THRESHOLD, SPECIES_CATALOG } from './species-config.js';

export function softmax(logits) {
  if (!logits || typeof logits.length !== 'number' || logits.length === 0) {
    throw new RangeError('logits must be a non-empty array or TypedArray');
  }

  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = Number(logits[i]);
    if (!Number.isFinite(v)) {
      throw new RangeError(`Non-finite logit at index ${i}`);
    }
    if (v > maxVal) maxVal = v;
  }

  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(Number(logits[i]) - maxVal);
    exps[i] = e;
    sum += e;
  }
  if (!Number.isFinite(sum) || sum <= 0) {
    throw new RangeError('Softmax normalization failed');
  }

  const probs = new Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = exps[i] / sum;
  }
  return probs;
}

export function interpretLogits(
  logits,
  {
    labels = SPECIES_CATALOG.map((s) => s.id),
    threshold = DEFAULT_CONFIDENCE_THRESHOLD,
    topK = 3,
  } = {}
) {
  if (!Array.isArray(labels) || labels.length !== logits.length) {
    throw new RangeError(
      `Label count (${labels?.length ?? 0}) does not match model output size (${logits?.length ?? 0})`
    );
  }
  const probs = softmax(logits);
  const catalogById = new Map(SPECIES_CATALOG.map((s) => [s.id, s]));

  const ranked = probs
    .map((probability, idx) => {
      const id = labels[idx];
      const meta = catalogById.get(id) || {
        id,
        nameTh: id,
        nameEn: id,
        scientificName: '',
        isInvasive: false,
        riskLevel: 'unknown',
        impactTh: '',
        actionTh: '',
      };
      return {
        ...meta,
        index: idx,
        probability,
      };
    })
    .sort((a, b) => b.probability - a.probability);

  const top = ranked[0];
  const isConfident = top.probability >= threshold;

  return {
    top,
    topK: ranked.slice(0, Math.min(topK, ranked.length)),
    all: ranked,
    isConfident,
    threshold,
    status: !isConfident ? 'uncertain' : top.isInvasive ? 'invasive' : 'native',
  };
}

/**
 * Pure cost & server-energy estimator for Cost Analysis section of GENIUS AI Rubric.
 * Assumptions are returned explicitly alongside outputs for paper transparency.
 */
export function estimateCloudVsEdge({
  monthlyUsers = 1000,
  scansPerUser = 20,
  cloudCostPer1kScansUsd = 1.5, // conservative managed vision API / serverless GPU baseline
  cloudWhPer1kScans = 120,      // conservative datacenter GPU + network transfer Wh per 1k calls
  edgeWhPer1kScans = 18,        // mobile on-device INT8 inference Wh per 1k scans (no upload/server)
  thGridKgCo2PerKwh = 0.4999,   // Thailand TGO grid emission factor reference (kgCO2e/kWh)
} = {}) {
  const users = Math.max(0, Number(monthlyUsers) || 0);
  const scans = Math.max(0, Number(scansPerUser) || 0);
  const totalScans = users * scans;

  const cloudMonthlyCostUsd = (totalScans / 1000) * cloudCostPer1kScansUsd;
  const edgeMonthlyCostUsd = 0;

  const cloudKwh = ((totalScans / 1000) * cloudWhPer1kScans) / 1000;
  const edgeKwh = ((totalScans / 1000) * edgeWhPer1kScans) / 1000;

  const cloudCo2Kg = cloudKwh * thGridKgCo2PerKwh;
  const edgeCo2Kg = edgeKwh * thGridKgCo2PerKwh;

  return {
    totalMonthlyScans: totalScans,
    cloudMonthlyCostUsd: Number(cloudMonthlyCostUsd.toFixed(2)),
    cloudAnnualCostUsd: Number((cloudMonthlyCostUsd * 12).toFixed(2)),
    edgeMonthlyCostUsd,
    edgeAnnualCostUsd: 0,
    cloudKwhMonthly: Number(cloudKwh.toFixed(4)),
    edgeKwhMonthly: Number(edgeKwh.toFixed(4)),
    co2SavedKgMonthly: Number(Math.max(0, cloudCo2Kg - edgeCo2Kg).toFixed(4)),
    assumptions: {
      cloudCostPer1kScansUsd,
      cloudWhPer1kScans,
      edgeWhPer1kScans,
      thGridKgCo2PerKwh,
    },
  };
}
