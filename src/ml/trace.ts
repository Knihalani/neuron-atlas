import type { Guess, Trace } from '../types';
import type { Lab, Mapped } from './analyzeModel';
import { toFloat32 } from './checkpoint';
import { CpuEngine } from './cpuEngine';
import { makeBatch } from './engine';

/** Neurons kept per token in the breakdown of its guess. */
export const MOVERS = 160;
/** Guesses are read out at no more places than this, evenly spread, to keep deep models quick. */
const MAX_STOPS = 13;

/**
 * Runs one sentence and records everything the model computed on the way. One
 * sentence is little work, so this always uses the CPU engine, which can be
 * watched from the inside.
 */
export async function traceSentence(lab: Lab, atlas: Pick<Mapped, 'group' | 'baseline'>, text: string, off: number | null = null): Promise<Trace> {
  const { spec, weights, codec, explainer } = lab;
  const { layerCount: L, headCount: H, hiddenSize: dim, intermediateSize: inter, headDim, kvHeadCount, qkv } = spec;
  const { ids, lead } = codec.encode(text, lab.maxTokens);
  if (ids.length <= lead) throw new Error('Type at least one word.');
  const T = ids.length;
  const N = L * inter;
  const stream = new Float32Array((L + 1) * T * dim);
  const attention = new Uint8Array(L * H * T * T);
  const read = new Float32Array(L * T * H * headDim);
  const engine = lab.engine instanceof CpuEngine ? lab.engine : new CpuEngine(spec, weights);
  const { activations } = await engine.run(makeBatch(spec, weights, [ids]), ids.map((_, i) => i), {
    silence: off === null ? undefined : { mask: atlas.group.map((g) => Number(g === off)), value: atlas.baseline.rest },
    probe: {
      stream: (layer, rows) => stream.set(rows, layer * T * dim),
      heads: (layer, rows) => read.set(rows, layer * T * H * headDim),
      qkv(layer, rows) {
        const scale = spec.scaleAttention ? 1 / Math.sqrt(headDim) : 1;
        const scores = new Float64Array(T);
        for (let h = 0; h < H; h++) {
          const shared = Math.floor((h * kvHeadCount) / H) * qkv.kvStride;
          for (let t = 0; t < T; t++) {
            let high = -Infinity;
            for (let s = 0; s <= t; s++) {
              let dot = 0;
              for (let d = 0; d < headDim; d++) dot += rows[t * qkv.width + h * qkv.qStride + d] * rows[s * qkv.width + qkv.kBase + shared + d];
              scores[s] = dot * scale;
              high = Math.max(high, scores[s]);
            }
            let total = 0;
            for (let s = 0; s <= t; s++) total += scores[s] = Math.exp(scores[s] - high);
            for (let s = 0; s <= t; s++) attention[((layer * H + h) * T + t) * T + s] = Math.round((scores[s] / total) * 255);
          }
        }
      },
    },
  });

  // The best guess so far: what the model would say if the stream went straight to the output.
  const count = Math.min(MAX_STOPS, L + 1);
  const stops = Array.from({ length: count }, (_, i) => Math.round((i * L) / (count - 1)));
  const asked = new Float32Array(T * count * dim);
  for (let t = 0; t < T; t++) stops.forEach((stop, i) => asked.set(stream.subarray((stop * T + t) * dim, (stop * T + t + 1) * dim), (t * count + i) * dim));
  const guesses: Guess[][][] = Array.from({ length: T }, () => []);
  const winners = new Uint32Array(T);
  await explainer.guess(asked, (r, chances) => {
    const t = Math.floor(r / count);
    const last = r % count === count - 1;
    const top = explainer.top(chances, last ? 6 : 2);
    if (last) winners[t] = top[0].id;
    guesses[t].push(top.map(({ word, p }) => ({ word, p })));
  });

  const final = (t: number) => stream.subarray((L * T + t) * dim, (L * T + t + 1) * dim);
  const directions = await Promise.all(ids.map((_, t) => explainer.towards(winners[t], final(t))));
  const along = (layer: number, t: number) => {
    let sum = 0;
    const at = (layer * T + t) * dim;
    for (let d = 0; d < dim; d++) sum += stream[at + d] * directions[t][d];
    return sum;
  };
  const score = Float32Array.from(ids, (_, t) => along(L, t));
  const startPush = Float32Array.from(ids, (_, t) => along(0, t));
  const attentionPush = new Float32Array(T * L);
  const neuronsPush = new Float32Array(T * L);
  const headPush = new Float32Array(T * L * H);
  const movers = new Uint32Array(T * MOVERS);
  const moverPush = new Float32Array(T * MOVERS);
  await explainer.writesAlong(directions, (t, writes) => {
    const push = writes.map((value, n) => value * activations[t * N + n]);
    weights.layers.forEach(({ down }, l) => {
      let sum = 0;
      for (let n = l * inter; n < (l + 1) * inter; n++) sum += push[n];
      if (down.bias) for (let d = 0; d < dim; d++) sum += down.bias[d] * directions[t][d];
      neuronsPush[t * L + l] = sum;
      attentionPush[t * L + l] = along(l + 1, t) - along(l, t) - sum;
    });
    const order = Uint32Array.from(push, (_, n) => n).sort((a, b) => Math.abs(push[b]) - Math.abs(push[a])).subarray(0, MOVERS);
    movers.set(order, t * MOVERS);
    order.forEach((n, i) => { moverPush[t * MOVERS + i] = push[n]; });
  });
  weights.layers.forEach(({ attentionOut: m }, l) => {
    const matrix = toFloat32({ dtype: m.dtype, shape: [m.inputs * m.outputs], bytes: m.bytes });
    const byInput = m.order === 'input-rows';
    for (let t = 0; t < T; t++) {
      const wanted = new Float32Array(m.inputs);
      for (let d = 0; d < dim; d++) {
        const value = directions[t][d];
        if (byInput) for (let i = 0; i < m.inputs; i++) wanted[i] += matrix[i * dim + d] * value;
        else for (let i = 0; i < m.inputs; i++) wanted[i] += matrix[d * m.inputs + i] * value;
      }
      for (let i = 0; i < m.inputs; i++) headPush[(t * L + l) * H + Math.floor(i / headDim)] += wanted[i] * read[(l * T + t) * m.inputs + i];
    }
  });
  return {
    text, tokens: ids.map(codec.text), lead, activations, stream, attention, stops, guesses,
    score, startPush, attentionPush, neuronsPush, headPush, movers, moverPush, off,
  };
}
