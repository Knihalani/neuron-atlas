import { FEATURES, PROBES } from '../probes';
import type { Atlas, ModelSpec, Probe } from '../types';
import type { RuntimeWeights } from './model';

/** The two matched sentences that test one concept, as columns of the response matrix. */
export interface ProbePair {
  concept: number;
  withConcept: number;
  without: number;
}

/** A pair only counts as evidence if it moves the neuron at least this many standard deviations. */
export const CLEAR_GAP = 0.5;

export function probePairs(probes: Probe[]): ProbePair[] {
  const pairs: ProbePair[] = [];
  probes.forEach((probe, index) => {
    if (probe.polarity !== 1) return;
    const without = probes.findIndex((other) => other.group === probe.group && other.polarity === -1);
    const concept = FEATURES.findIndex((feature) => feature.id === probe.feature);
    if (without >= 0 && concept >= 0) pairs.push({ concept, withConcept: index, without });
  });
  return pairs;
}

export interface Baseline {
  mean: Float32Array;
  sd: Float32Array;
}

/** Each neuron's own mean and spread over the probe sentences: the yardstick for "fires more than usual". */
export function measureBaseline(activations: Float32Array, neurons: number, probes: number): Baseline {
  const mean = new Float32Array(neurons);
  const sd = new Float32Array(neurons);
  for (let n = 0; n < neurons; n++) {
    let sum = 0;
    for (let p = 0; p < probes; p++) sum += activations[n * probes + p];
    const average = sum / probes;
    let squares = 0;
    for (let p = 0; p < probes; p++) squares += (activations[n * probes + p] - average) ** 2;
    mean[n] = average;
    sd[n] = Math.sqrt(squares / Math.max(1, probes - 1)) || 1;
  }
  return { mean, sd };
}

export function toResponses(activations: Float32Array, neurons: number, probes: number, baseline: Baseline): Float32Array {
  const out = new Float32Array(activations.length);
  for (let n = 0; n < neurons; n++) {
    for (let p = 0; p < probes; p++) out[n * probes + p] = (activations[n * probes + p] - baseline.mean[n]) / baseline.sd[n];
  }
  return out;
}

/** Length of the vector each neuron writes into the residual stream. */
export function outputNorms(weights: RuntimeWeights, spec: ModelSpec): Float32Array {
  const { layerCount, intermediateSize, hiddenSize } = spec;
  const norms = new Float32Array(layerCount * intermediateSize);
  for (let layer = 0; layer < layerCount; layer++) {
    const down = weights.layers[layer].downWeight;
    for (let unit = 0; unit < intermediateSize; unit++) {
      let sum = 0;
      for (let d = 0; d < hiddenSize; d++) sum += down[unit * hiddenSize + d] ** 2;
      norms[layer * intermediateSize + unit] = Math.sqrt(sum);
    }
  }
  return norms;
}

function percentileRanks(values: Float32Array): Float32Array {
  const order = Array.from(values.keys()).sort((a, b) => values[a] - values[b]);
  const ranks = new Float32Array(values.length);
  order.forEach((index, rank) => { ranks[index] = rank / Math.max(1, values.length - 1); });
  return ranks;
}

/**
 * Turns raw responses into everything the interface shows. Pure, so a saved
 * example and a freshly analysed model go through exactly the same maths.
 */
export function buildAtlas(input: {
  model: ModelSpec;
  responses: Float32Array;
  norms: Float32Array;
  baseline: Baseline;
  backend: Atlas['backend'];
  warnings?: string[];
  probes?: Probe[];
}): Atlas {
  const { model, responses, norms, baseline, backend } = input;
  const probes = input.probes ?? PROBES;
  const pairs = probePairs(probes);
  const concepts = FEATURES.length;
  const neurons = model.layerCount * model.intermediateSize;
  const scores = new Float32Array(neurons * concepts);
  const concept = new Uint8Array(neurons);
  const score = new Float32Array(neurons);
  const consistent = new Uint8Array(neurons);
  const pairCounts = new Uint8Array(concepts);
  for (const pair of pairs) pairCounts[pair.concept]++;

  for (let n = 0; n < neurons; n++) {
    const row = n * probes.length;
    for (const pair of pairs) {
      scores[n * concepts + pair.concept] += (responses[row + pair.withConcept] - responses[row + pair.without]) / pairCounts[pair.concept];
    }
    let best = 0;
    for (let c = 1; c < concepts; c++) {
      if (Math.abs(scores[n * concepts + c]) > Math.abs(scores[n * concepts + best])) best = c;
    }
    concept[n] = best;
    score[n] = scores[n * concepts + best];
    consistent[n] = pairs.every((pair) =>
      pair.concept !== best || (responses[row + pair.withConcept] - responses[row + pair.without]) * Math.sign(score[n]) >= CLEAR_GAP) ? 1 : 0;
  }

  return {
    model,
    neuronCount: neurons,
    probes,
    pairs,
    concepts: FEATURES,
    responses,
    scores,
    concept,
    score,
    consistent,
    norms,
    outputRank: percentileRanks(norms),
    baseline,
    backend,
    warnings: input.warnings ?? [],
  };
}

/** Neurons whose 16-concept profile points the same way, most alike first. */
export function similarNeurons(atlas: Atlas, neuron: number, limit = 6): Array<{ neuron: number; similarity: number }> {
  const width = atlas.concepts.length;
  const { scores } = atlas;
  let own = 0;
  for (let c = 0; c < width; c++) own += scores[neuron * width + c] ** 2;
  const found: Array<{ neuron: number; similarity: number }> = [];
  for (let n = 0; n < atlas.neuronCount; n++) {
    if (n === neuron) continue;
    let dot = 0;
    let norm = 0;
    for (let c = 0; c < width; c++) {
      const value = scores[n * width + c];
      dot += value * scores[neuron * width + c];
      norm += value * value;
    }
    const similarity = dot / (Math.sqrt(own * norm) || 1);
    if (found.length < limit || similarity > found[found.length - 1].similarity) {
      found.push({ neuron: n, similarity });
      found.sort((a, b) => b.similarity - a.similarity);
      if (found.length > limit) found.pop();
    }
  }
  return found;
}

/**
 * How strongly a set of neuron responses expresses each concept: the average
 * response of that concept's consistent neurons, each counted in the direction
 * it normally moves, scaled by how much that average varies across the probes.
 */
export function conceptReader(atlas: Atlas): (responses: Float32Array, offset?: number) => Float32Array {
  const width = atlas.concepts.length;
  const read = (at: (neuron: number) => number) => {
    const sums = new Float32Array(width);
    const counts = new Uint32Array(width);
    for (let n = 0; n < atlas.neuronCount; n++) {
      if (!atlas.consistent[n]) continue;
      const value = Math.max(-6, Math.min(6, at(n)));
      sums[atlas.concept[n]] += atlas.score[n] > 0 ? value : -value;
      counts[atlas.concept[n]]++;
    }
    for (let c = 0; c < width; c++) sums[c] /= counts[c] || 1;
    return sums;
  };
  const probes = atlas.probes.length;
  const spread = new Float32Array(width);
  for (let p = 0; p < probes; p++) {
    const reading = read((n) => atlas.responses[n * probes + p]);
    for (let c = 0; c < width; c++) spread[c] += reading[c] ** 2 / probes;
  }
  for (let c = 0; c < width; c++) spread[c] = Math.sqrt(spread[c]) || 1;
  return (responses, offset = 0) => read((n) => responses[offset + n]).map((value, c) => value / spread[c]);
}
