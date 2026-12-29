import { DEFAULT_CONFIDENCE_THRESHOLD, SPECIES_CATALOG, getSpeciesById } from './species-config.js';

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

  const exps = Array.from(logits, (v) => Math.exp(Number(v) - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/**
 * Turns raw model output into a ranked list and one status:
 * 'uncertain' below the threshold, otherwise the category of the top species.
 */
export function interpretLogits(
  logits,
  { labels = SPECIES_CATALOG.map((s) => s.id), threshold = DEFAULT_CONFIDENCE_THRESHOLD, topK = 3 } = {}
) {
  if (labels.length !== logits.length) {
    throw new RangeError(`Label count (${labels.length}) does not match model output size (${logits.length})`);
  }

  const ranked = softmax(logits)
    .map((probability, i) => {
      const species = getSpeciesById(labels[i]);
      if (!species) throw new RangeError(`Label '${labels[i]}' is not in species-config.js`);
      return { ...species, probability };
    })
    .sort((a, b) => b.probability - a.probability);

  const top = ranked[0];
  const isConfident = top.probability >= threshold;
  return {
    top,
    topK: ranked.slice(0, topK),
    isConfident,
    threshold,
    status: isConfident ? top.category : 'uncertain',
  };
}
