import { PATTERNS, tokenViews, type Pattern } from '../corpus';
import { FEATURES } from '../probes';
import type { Atlas, Baseline, CorpusToken, Group, ModelSpec, Probe } from '../types';

/** The two matched sentences that test one concept, as indexes into the sentence list. */
export interface ProbePair { concept: number; withConcept: number; without: number }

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

export const TOPS = 4;
export const NO_TOKEN = 65535;

/** A neuron joins a group only if its firing tracks the trigger this well overall, and in each half of the text by itself. */
export const MATCH = 0.17;
export const MATCH_HALF = 0.09;
/** Groups smaller than this are too few neurons to say anything about. */
const SMALLEST = 24;

/** Gated MLPs fire in both directions; the others only upwards. */
export const firing = (spec: ModelSpec, value: number) => (spec.gated ? Math.abs(value) : Math.max(0, value));

/**
 * Finds what sets each neuron off, by comparing when it fires with a list of
 * plain yes-or-no facts about the text. `activations` is tokens × neurons.
 */
export function findTriggers(spec: ModelSpec, sentences: string[], tokens: CorpusToken[], activations: Float32Array, patterns: Pattern[] = PATTERNS) {
  const neurons = spec.layerCount * spec.intermediateSize;
  const count = tokens.length;
  const views = sentences.flatMap((text, s) => tokenViews(text, tokens.filter((token) => token.sentence === s).map((token) => token.text)));

  // Models treat the very first word unusually, so it is shown but never counted.
  const counted = tokens.map((token, i) => i > 0 && tokens[i - 1].sentence === token.sentence);
  const half = tokens.map((token) => (token.sentence % 4 < 2 ? 0 : 1));
  const facts = views.map((view, i) => (counted[i] ? patterns.flatMap((pattern, p) => (pattern.test(view) ? [p] : [])) : []));

  const sum = [new Float64Array(neurons), new Float64Array(neurons)];
  const square = [new Float64Array(neurons), new Float64Array(neurons)];
  const rest = new Float32Array(neurons);
  const during = patterns.map(() => [new Float32Array(neurons), new Float32Array(neurons)]);
  const sizes = patterns.map(() => [0, 0]);
  const totals = [0, 0];
  const fired = new Float32Array(neurons);
  for (let t = 0; t < count; t++) {
    if (!counted[t]) continue;
    const h = half[t];
    totals[h]++;
    for (let n = 0; n < neurons; n++) {
      const value = activations[t * neurons + n];
      rest[n] += value;
      const f = fired[n] = firing(spec, value);
      sum[h][n] += f;
      square[h][n] += f * f;
    }
    for (const p of facts[t]) {
      sizes[p][h]++;
      const row = during[p][h];
      for (let n = 0; n < neurons; n++) row[n] += fired[n];
    }
  }
  const all = totals[0] + totals[1];
  const baseline: Baseline = { mean: new Float32Array(neurons), sd: new Float32Array(neurons), rest: rest.map((value) => value / all) };
  for (let n = 0; n < neurons; n++) {
    const mean = (sum[0][n] + sum[1][n]) / all;
    baseline.mean[n] = mean;
    baseline.sd[n] = Math.sqrt(Math.max(0, (square[0][n] + square[1][n]) / all - mean * mean)) || 1;
  }

  const correlation = (x: number, xx: number, xy: number, y: number, n: number) => {
    const spread = Math.sqrt((xx / n - (x / n) ** 2) * (y / n) * (1 - y / n));
    return spread > 1e-9 ? (xy / n - (x / n) * (y / n)) / spread : 0;
  };
  const best = new Int16Array(neurons).fill(-1);
  const match = new Float32Array(neurons);
  patterns.forEach((_, p) => {
    if (sizes[p][0] < 3 || sizes[p][1] < 3) return;
    const [a, b] = during[p];
    for (let n = 0; n < neurons; n++) {
      const r = correlation(sum[0][n] + sum[1][n], square[0][n] + square[1][n], a[n] + b[n], sizes[p][0] + sizes[p][1], all);
      if (r < MATCH || r <= match[n]) continue;
      if ([a, b].some((part, h) => correlation(sum[h][n], square[h][n], part[n], sizes[p][h], totals[h]) < MATCH_HALF)) continue;
      match[n] = r;
      best[n] = p;
    }
  });

  // The strongest places, at most one per sentence, so examples are not four words of the same line.
  const tops = new Uint16Array(neurons * TOPS).fill(NO_TOKEN);
  const topValue = new Float32Array(neurons * TOPS);
  for (let t = 0; t < count; t++) {
    if (!counted[t]) continue;
    for (let n = 0; n < neurons; n++) {
      const value = firing(spec, activations[t * neurons + n]);
      const o = n * TOPS;
      if (value <= topValue[o + TOPS - 1]) continue;
      let at = TOPS - 1;
      for (let k = 0; k < TOPS; k++) if (tops[o + k] !== NO_TOKEN && tokens[tops[o + k]].sentence === tokens[t].sentence) at = k;
      if (value <= topValue[o + at]) continue;
      for (; at > 0 && topValue[o + at - 1] < value; at--) {
        tops[o + at] = tops[o + at - 1];
        topValue[o + at] = topValue[o + at - 1];
      }
      tops[o + at] = t;
      topValue[o + at] = value;
    }
  }
  return { baseline, best, match, tops };
}

export function makeGroups(spec: ModelSpec, tokens: number, best: Int16Array, match: Float32Array, baseline: Baseline, activations: Float32Array, patterns: Pattern[] = PATTERNS): { groups: Group[]; group: Uint8Array } {
  const neurons = best.length;
  const sizes = new Uint32Array(patterns.length);
  for (const p of best) if (p >= 0) sizes[p]++;
  const kept = [...sizes.keys()].filter((p) => sizes[p] >= SMALLEST).sort((a, b) => sizes[b] - sizes[a]);
  const unclear = kept.length;
  const group = new Uint8Array(neurons);
  best.forEach((p, n) => {
    const k = kept.indexOf(p);
    group[n] = k < 0 ? unclear : k;
    if (k < 0) match[n] = 0;
  });
  const groups: Group[] = [...kept.map((p) => patterns[p]), { id: 'unclear', label: 'No clear trigger', family: 'unclear' as const }].map((pattern, id) => ({
    id, pattern: pattern.id, label: pattern.label, family: pattern.family, size: 0,
    layers: new Array<number>(spec.layerCount).fill(0), heat: new Float32Array(tokens),
  }));
  group.forEach((k, n) => {
    groups[k].size++;
    groups[k].layers[Math.floor(n / spec.intermediateSize)]++;
  });
  for (let t = 0; t < tokens; t++) {
    for (let n = 0; n < neurons; n++) {
      const z = (firing(spec, activations[t * neurons + n]) - baseline.mean[n]) / baseline.sd[n];
      groups[group[n]].heat[t] += Math.min(8, z) / groups[group[n]].size;
    }
  }
  return { groups, group };
}

export function percentileRanks(values: Float32Array): Float32Array {
  const order = new Uint32Array(values.length).map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const ranks = new Float32Array(values.length);
  order.forEach((index, rank) => { ranks[index] = rank / Math.max(1, values.length - 1); });
  return ranks;
}

/** A group's strongest average response in the test text. */
export const peak = (heat: Float32Array) => heat.reduce((a, b) => Math.max(a, b), 1e-3);

/** The places a group fires hardest, at most one per sentence, strongest first. */
export function hottest(atlas: Pick<Atlas, 'tokens'>, heat: Float32Array, limit: number): number[] {
  const best = new Map<number, number>();
  atlas.tokens.forEach((token, t) => {
    if (!t || atlas.tokens[t - 1].sentence !== token.sentence) return;
    const now = best.get(token.sentence);
    if (now === undefined || heat[t] > heat[now]) best.set(token.sentence, t);
  });
  return [...best.values()].sort((a, b) => heat[b] - heat[a]).slice(0, limit);
}
