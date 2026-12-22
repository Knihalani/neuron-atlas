import { TEXTS } from '../corpus';
import { FEATURES, PROBES } from '../probes';
import type { Atlas, CorpusToken, Effect, Guess, ModelSpec, Reading } from '../types';
import { findTriggers, firing, hottest, makeGroups, NO_TOKEN, peak, percentileRanks, probePairs, TOPS } from './analyze';
import { Explainer, measureContributions } from './effects';
import { runSentences, type Engine, type Silence } from './engine';
import type { Weights } from './model';
import type { TextCodec } from './tokenizer';

/** A loaded model and everything needed to ask it questions. Shared by the browser worker and the example builder. */
export interface Lab {
  spec: ModelSpec;
  weights: Weights;
  engine: Engine;
  codec: TextCodec;
  explainer: Explainer;
  maxTokens: number;
}

export async function analyzeModel(lab: Lab, options: { warnings?: string[]; onProgress?: (fraction: number) => void } = {}): Promise<Atlas> {
  const { spec, weights, engine, codec, maxTokens } = lab;
  const encoded = TEXTS.map((text) => codec.encode(text, maxTokens));
  if (encoded.some(({ ids, lead }) => ids.length <= lead)) throw new Error('This model’s tokenizer could not read the test sentences');
  const neurons = spec.layerCount * spec.intermediateSize;
  const dim = spec.hiddenSize;
  const run = await runSentences(spec, weights, engine, encoded.map(({ ids }) => ids), { everyToken: true, onProgress: options.onProgress });
  if (!run.hidden.every(Number.isFinite)) throw new Error('The model produced invalid numbers. Its weights may be damaged.');

  // Drop the special tokens some models put in front, in place.
  const tokens: CorpusToken[] = [];
  const last: number[] = [];
  let row = 0;
  encoded.forEach(({ ids, lead }, sentence) => {
    ids.forEach((id, i) => {
      if (i >= lead) {
        run.activations.copyWithin(tokens.length * neurons, row * neurons, (row + 1) * neurons);
        run.hidden.copyWithin(tokens.length * dim, row * dim, (row + 1) * dim);
        tokens.push({ text: codec.text(id), sentence });
      }
      row++;
    });
    last.push(tokens.length - 1);
  });

  const { baseline, best, match, tops } = findTriggers(spec, TEXTS, tokens, run.activations);
  const { groups, group } = makeGroups(spec, tokens.length, best, match, baseline, run.activations);

  const ends = new Float32Array(PROBES.length * neurons);
  const states = new Float32Array(PROBES.length * dim);
  PROBES.forEach((_, p) => {
    ends.set(run.activations.subarray(last[p] * neurons, (last[p] + 1) * neurons), p * neurons);
    states.set(run.hidden.subarray(last[p] * dim, (last[p] + 1) * dim), p * dim);
  });
  const { norms, contributions } = measureContributions(spec, weights, probePairs(PROBES), FEATURES.length, ends, states);
  return {
    model: spec, neuronCount: neurons, sentences: TEXTS, tokens, groups, group, match, tops, concepts: FEATURES, contributions,
    outputRank: percentileRanks(norms), baseline, backend: engine.backend, warnings: options.warnings ?? [],
  };
}

/** The model's guesses after every token of the test text, so the bundled example can be read without its weights. */
export async function corpusGuesses({ spec, weights, engine, codec, explainer, maxTokens }: Lab): Promise<Guess[][]> {
  const out: Guess[][] = [];
  for (const text of TEXTS) {
    const { ids, lead } = codec.encode(text, maxTokens);
    const { hidden } = await runSentences(spec, weights, engine, [ids], { everyToken: true });
    await explainer.guess(hidden.subarray(lead * spec.hiddenSize), (_, p) => { out.push(explainer.top(p, 3).map(({ word, p: chance }) => ({ word, p: chance }))); });
  }
  return out;
}

export type Mapped = Pick<Atlas, 'baseline' | 'group' | 'tokens' | 'groups' | 'tops'>;

const PLACES = 8;

/**
 * Switches neurons off where they fire hardest and compares the model's
 * next-word guesses. Off means held at their average, so nothing else about the
 * model changes. An equal number of random neurons in the same layers shows how
 * much of the difference any neurons would have made.
 */
export async function measureEffect(lab: Lab, atlas: Mapped, target: { group: number } | { neuron: number }): Promise<Effect> {
  const { spec, weights, engine, codec, explainer } = lab;
  const size = spec.intermediateSize;
  const neurons = spec.layerCount * size;
  const mask = new Uint8Array(neurons);
  let places: number[];
  if ('group' in target) {
    atlas.group.forEach((k, n) => { mask[n] = k === target.group ? 1 : 0; });
    places = hottest(atlas, atlas.groups[target.group].heat, PLACES);
  } else {
    mask[target.neuron] = 1;
    places = [...atlas.tops.subarray(target.neuron * TOPS, (target.neuron + 1) * TOPS)].filter((t) => t !== NO_TOKEN);
  }
  if (!places.length) return { shift: 0, control: 0, helps: [], holds: [], cases: [] };

  const control = new Uint8Array(neurons);
  let seed = 7;
  for (let l = 0; l < spec.layerCount; l++) {
    let left = mask.subarray(l * size, (l + 1) * size).reduce((a, b) => a + b, 0);
    // A group that fills most of a layer leaves too few others to choose from, so members may be drawn too.
    const free = size - left >= left;
    while (left) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const n = l * size + (seed >>> 8) % size;
      if (control[n] || (free && mask[n])) continue;
      control[n] = 1;
      left--;
    }
  }

  const prefixes = places.map((t) => {
    let first = t;
    while (first && atlas.tokens[first - 1].sentence === atlas.tokens[t].sentence) first--;
    const { ids, lead } = codec.encode(TEXTS[atlas.tokens[t].sentence], lab.maxTokens);
    return ids.slice(0, lead + t - first + 1);
  });
  const chances: Float32Array[][] = [];
  for (const silence of [undefined, { mask, value: atlas.baseline.rest }, { mask: control, value: atlas.baseline.rest }] as Array<Silence | undefined>) {
    const { hidden } = await runSentences(spec, weights, engine, prefixes, { silence });
    const rows: Float32Array[] = [];
    await explainer.guess(hidden, (r, p) => { rows[r] = p; });
    chances.push(rows);
  }
  const [normal, off, random] = chances;
  const moved = (a: Float32Array, b: Float32Array) => a.reduce((sum, p, i) => sum + Math.abs(p - b[i]), 0) / 2;
  const average = (rows: Float32Array[]) => rows.reduce((sum, row, i) => sum + moved(normal[i], row), 0) / rows.length;
  const lost = new Float32Array(normal[0].length);
  normal.forEach((row, i) => row.forEach((p, word) => { lost[word] += p - off[i][word]; }));

  const cases = places.map((at, i) => {
    const show = (from: Float32Array): Guess[] => explainer.top(from, 4).map(({ word, p }) => ({ word, p }));
    return { at, before: show(normal[i]), after: show(off[i]), moved: moved(normal[i], off[i]) };
  }).sort((a, b) => b.moved - a.moved).map(({ at, before, after }) => ({ at, before, after }));
  return { shift: average(off), control: average(random), helps: explainer.best(lost, 6), holds: explainer.best(lost.map((x) => -x), 6), cases };
}

/** Runs any sentence, and again with a group switched off if asked. Every token counts only the words up to it. */
export async function readSentence(lab: Lab, atlas: Mapped, text: string, off: number | null): Promise<Reading> {
  const { spec, weights, engine, codec, explainer } = lab;
  const { ids, lead } = codec.encode(text, lab.maxTokens);
  if (ids.length <= lead) throw new Error('Type at least one word.');
  const neurons = spec.layerCount * spec.intermediateSize;
  const { baseline } = atlas;
  const guesses = async (hidden: Float32Array) => {
    const out: Guess[][] = [];
    await explainer.guess(hidden.subarray(lead * spec.hiddenSize), (r, p) => { out[r] = explainer.top(p).map(({ word, p: chance }) => ({ word, p: chance })); });
    return out;
  };
  const normal = await runSentences(spec, weights, engine, [ids], { everyToken: true });
  const responses = normal.activations.slice(lead * neurons);
  for (let i = 0; i < responses.length; i++) {
    const n = i % neurons;
    responses[i] = (firing(spec, responses[i]) - baseline.mean[n]) / baseline.sd[n];
  }
  const tokens = ids.slice(lead).map(codec.text);
  const levels = atlas.groups.map(() => new Float32Array(tokens.length));
  tokens.forEach((_, t) => {
    for (let n = 0; n < neurons; n++) levels[atlas.group[n]][t] += Math.min(8, responses[t * neurons + n]);
  });
  levels.forEach((row, g) => {
    const most = peak(atlas.groups[g].heat) * atlas.groups[g].size;
    row.forEach((sum, t) => { row[t] = sum / most; });
  });
  let without: Reading['without'] = null;
  if (off !== null) {
    const mask = atlas.group.map((k) => (k === off ? 1 : 0));
    const changed = await runSentences(spec, weights, engine, [ids], { everyToken: true, silence: { mask, value: baseline.rest } });
    without = { group: off, guesses: await guesses(changed.hidden) };
  }
  return { text, tokens, levels, responses, guesses: await guesses(normal.hidden), without };
}
