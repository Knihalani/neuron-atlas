import type { Explanation, ModelSpec } from '../types';
import { toFloat32, type RawTensor } from './checkpoint';
import type { ProbePair } from './analyze';
import { KERNEL_BASE, openKernels } from './cpuEngine';
import type { Matrix, Weights } from './model';

/** Decodes a stored matrix to numbers without changing its layout. */
const values = (m: Matrix) => toFloat32({ dtype: m.dtype, shape: [m.inputs * m.outputs], bytes: m.bytes });

/** Length of what each neuron writes, and how far that points along each of `directions`. */
export function projectWrites(spec: ModelSpec, weights: Weights, directions: Float32Array[]): { norms: Float32Array; along: Float32Array } {
  const { intermediateSize: inter, hiddenSize: dim, layerCount } = spec;
  const wide = directions.length;
  const norms = new Float32Array(layerCount * inter);
  const along = new Float32Array(layerCount * inter * wide);
  weights.layers.forEach((layer, l) => {
    const data = values(layer.down);
    const base = l * inter;
    const square = new Float32Array(inter);
    if (layer.down.order === 'input-rows') {
      for (let n = 0; n < inter; n++) {
        for (let d = 0; d < dim; d++) square[n] += data[n * dim + d] ** 2;
        for (let c = 0; c < wide; c++) {
          let sum = 0;
          const direction = directions[c];
          for (let d = 0; d < dim; d++) sum += data[n * dim + d] * direction[d];
          along[(base + n) * wide + c] = sum;
        }
      }
    } else {
      const sums = new Float32Array(inter * wide);
      for (let d = 0; d < dim; d++) {
        const row = data.subarray(d * inter, (d + 1) * inter);
        for (let n = 0; n < inter; n++) square[n] += row[n] ** 2;
        for (let c = 0; c < wide; c++) {
          const scale = directions[c][d];
          for (let n = 0; n < inter; n++) sums[c * inter + n] += row[n] * scale;
        }
      }
      for (let c = 0; c < wide; c++) for (let n = 0; n < inter; n++) along[(base + n) * wide + c] = sums[c * inter + n];
    }
    for (let n = 0; n < inter; n++) norms[base + n] = Math.sqrt(square[n]);
  });
  return { norms, along };
}

/**
 * How much of the model's own separation of a concept each neuron supplies.
 *
 * Everything a transformer computes is added into one running vector, so the
 * difference between two sentences at the end is exactly the sum of what each
 * part added. Taking each neuron's change in activation times the direction it
 * writes, measured along that final difference, gives its share. Over all
 * neurons, attention and the word itself, the shares of a concept total 1.
 */
export function measureContributions(
  spec: ModelSpec, weights: Weights, pairs: ProbePair[], concepts: number,
  activations: Float32Array, hidden: Float32Array,
): { norms: Float32Array; contributions: Float32Array } {
  const dim = spec.hiddenSize;
  const neurons = spec.layerCount * spec.intermediateSize;
  const directions = Array.from({ length: concepts }, () => new Float32Array(dim));
  for (const pair of pairs) {
    for (let d = 0; d < dim; d++) directions[pair.concept][d] += hidden[pair.withConcept * dim + d] - hidden[pair.without * dim + d];
  }
  for (const direction of directions) {
    // Scaled the way the final norm scales, which quiets a few huge dimensions the output ignores.
    let total = 0;
    for (let d = 0; d < dim; d++) {
      const g = weights.finalNorm.weight[d] ** 2;
      total += g * direction[d] ** 2;
      direction[d] *= g;
    }
    if (total) for (let d = 0; d < dim; d++) direction[d] /= total;
  }
  const { norms, along } = projectWrites(spec, weights, directions);
  const contributions = new Float32Array(neurons * concepts);
  for (const pair of pairs) {
    for (let n = 0; n < neurons; n++) {
      contributions[n * concepts + pair.concept] += (activations[pair.withConcept * neurons + n] - activations[pair.without * neurons + n]) * along[n * concepts + pair.concept];
    }
  }
  return { norms, contributions };
}

/** Indexes of the largest values among those allowed, biggest first. */
function largest(values: Float32Array, limit: number, allow: (index: number) => boolean, from = 0, to = values.length): number[] {
  const found: number[] = [];
  for (let i = from; i < to; i++) {
    if (found.length === limit && values[i] <= values[found[limit - 1]]) continue;
    if (!allow(i)) continue;
    let at = found.length;
    while (at && values[found[at - 1]] < values[i]) at--;
    found.splice(at, 0, i);
    if (found.length > limit) found.pop();
  }
  return found;
}

/** Tokenizers number common words first. Past these come fragments and strings the model barely trained on. */
const COMMON_TOKENS = 20000;

/**
 * Answers "what does this neuron do to the rest of the model" straight from the
 * weights, without running anything. Prepares its tables on the first question,
 * after which each answer takes a few milliseconds.
 */
export class Explainer {
  private tables?: { room: ReturnType<typeof openKernels>; writes: number; reads: number; words: number; wordCount: number; ask: number; answer: number };
  private readable = new Map<number, boolean>();

  constructor(private spec: ModelSpec, private weights: Weights, private loadUnembedding: () => Promise<RawTensor>, private word: (id: number) => string) {}

  private async prepare() {
    const { hiddenSize: dim, intermediateSize: inter, layerCount } = this.spec;
    const neurons = layerCount * inter;
    const table = await this.loadUnembedding();
    const wordCount = Math.min(COMMON_TOKENS, table.shape[0], this.spec.vocabSize);
    const room = openKernels();
    let top = KERNEL_BASE;
    const reserve = (floats: number) => { const at = top; top += Math.ceil(floats / 4) * 16; return at; };
    const writes = reserve(neurons * dim);
    const reads = reserve(neurons * dim);
    const words = reserve(wordCount * dim);
    const ask = reserve(BATCH * dim);
    const answer = reserve(BATCH * Math.max(neurons, wordCount));
    room.memory.grow(Math.ceil(Math.max(0, top - room.memory.buffer.byteLength) / 65536));
    const all = new Float32Array(room.memory.buffer);

    // One unit-length row per neuron: what it adds to the running vector, and what it looks for there.
    const fill = (to: number, m: Matrix, byNeuron: boolean, scale?: Float32Array) => {
      const data = values(m);
      const wide = byNeuron ? dim : data.length / dim;
      for (let n = 0; n < inter; n++) {
        const row = all.subarray(to / 4 + n * dim, to / 4 + (n + 1) * dim);
        let square = 0;
        for (let d = 0; d < dim; d++) {
          row[d] = data[byNeuron ? n * wide + d : d * wide + n] * (scale ? scale[d] : 1);
          square += row[d] ** 2;
        }
        const length = Math.sqrt(square) || 1;
        for (let d = 0; d < dim; d++) row[d] /= length;
      }
    };
    this.weights.layers.forEach((layer, l) => {
      const at = l * inter * dim * 4;
      fill(writes + at, layer.down, layer.down.order === 'input-rows');
      // In gated MLPs the gates come first, and they decide whether the neuron fires.
      fill(reads + at, layer.up, layer.up.order === 'output-rows', layer.norm2.weight);
    });
    const { weight } = this.weights.finalNorm;
    const rows = toFloat32({ dtype: table.dtype, shape: [wordCount * dim], bytes: table.bytes.subarray(0, (table.bytes.length / table.shape[0]) * wordCount) });
    for (let i = 0; i < rows.length; i++) all[words / 4 + i] = rows[i] * weight[i % dim];
    return { room, writes, reads, words, wordCount, ask, answer };
  }

  async explain(neurons: number[], limit = 6): Promise<Explanation[]> {
    const t = this.tables ??= await this.prepare();
    const { hiddenSize: dim, intermediateSize: inter, layerCount } = this.spec;
    const all = new Float32Array(t.room.memory.buffer);
    const out: Explanation[] = [];
    for (let first = 0; first < neurons.length; first += BATCH) {
      const group = neurons.slice(first, first + BATCH);
      const compare = (side: number, table: number, rows: number, answer: (i: number, row: Float32Array) => void) => {
        group.forEach((n, i) => all.copyWithin(t.ask / 4 + i * dim, side / 4 + n * dim, side / 4 + (n + 1) * dim));
        t.room.kernels.matmul(t.ask, table, 0, t.answer, group.length, dim, rows);
        group.forEach((_, i) => answer(i, all.subarray(t.answer / 4 + i * rows, t.answer / 4 + (i + 1) * rows)));
      };
      const strongest = (cosines: Float32Array, from: number, to: number) => (
        largest(cosines.map(Math.abs), limit, () => true, from * inter, to * inter).map((neuron) => ({ neuron, weight: cosines[neuron] }))
      );
      const found: Explanation[] = group.map(() => ({ promotes: [], suppresses: [], feeds: [], fedBy: [] }));
      const layerOf = (i: number) => Math.floor(group[i] / inter);
      const count = layerCount * inter;
      compare(t.writes, t.reads, count, (i, row) => { found[i].feeds = strongest(row, layerOf(i) + 1, layerCount); });
      compare(t.reads, t.writes, count, (i, row) => { found[i].fedBy = strongest(row, 0, layerOf(i)); });
      compare(t.writes, t.words, t.wordCount, (i, row) => {
        found[i].promotes = largest(row, limit, this.isWord).map(this.word);
        found[i].suppresses = largest(row.map((value) => -value), limit, this.isWord).map(this.word);
      });
      out.push(...found);
    }
    return out;
  }

  private isWord = (id: number) => {
    let known = this.readable.get(id);
    if (known === undefined) {
      const text = this.word(id);
      this.readable.set(id, known = /[\p{L}\p{N}\p{P}\p{S}]/u.test(text) && !/\ufffd|^<.*>$/.test(text));
    }
    return known;
  };
}

/** Questions answered together when explaining many neurons at once. */
const BATCH = 64;
