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

interface Tables { room: ReturnType<typeof openKernels>; writes: number; reads: number; words: number; wordCount: number; ask: number; answer: number; writeNorms: Float32Array; meanWord: Float32Array }

/**
 * Answers "what does this neuron do to the rest of the model" straight from the
 * weights, without running anything. Prepares its tables on the first question,
 * after which each answer takes a few milliseconds.
 */
export class Explainer {
  private tables?: Promise<Tables>;
  private readable = new Map<number, boolean>();

  constructor(private spec: ModelSpec, private weights: Weights, private loadUnembedding: () => Promise<RawTensor>, private word: (id: number) => string) {}

  private async prepare(): Promise<Tables> {
    const { hiddenSize: dim, intermediateSize: inter, layerCount } = this.spec;
    const neurons = layerCount * inter;
    const table = await this.loadUnembedding();
    const wordCount = Math.min(table.shape[0], this.spec.vocabSize);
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
    const writeNorms = new Float32Array(neurons);
    const fill = (to: number, m: Matrix, byNeuron: boolean, scale?: Float32Array, norms?: Float32Array) => {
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
        if (norms) norms[n] = Math.sqrt(square);
        for (let d = 0; d < dim; d++) row[d] /= length;
      }
    };
    this.weights.layers.forEach((layer, l) => {
      const at = l * inter * dim * 4;
      fill(writes + at, layer.down, layer.down.order === 'input-rows', undefined, writeNorms.subarray(l * inter, (l + 1) * inter));
      // In gated MLPs the gates come first, and they decide whether the neuron fires.
      fill(reads + at, layer.up, layer.up.order === 'output-rows', layer.norm2.weight);
    });
    all.set(toFloat32({ dtype: table.dtype, shape: [wordCount * dim], bytes: table.bytes.subarray(0, (table.bytes.length / table.shape[0]) * wordCount) }), words / 4);
    const meanWord = new Float32Array(dim);
    for (let w = 0; w < wordCount; w++) for (let d = 0; d < dim; d++) meanWord[d] += all[words / 4 + w * dim + d] / wordCount;
    return { room, writes, reads, words, wordCount, ask, answer, writeNorms, meanWord };
  }

  async explain(neurons: number[], limit = 6): Promise<Explanation[]> {
    const t = await (this.tables ??= this.prepare());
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
      // The final norm rescales each dimension before words are chosen.
      const { weight } = this.weights.finalNorm;
      const common = Math.min(COMMON_TOKENS, t.wordCount);
      group.forEach((n, i) => { for (let d = 0; d < dim; d++) all[t.ask / 4 + i * dim + d] = all[t.writes / 4 + n * dim + d] * weight[d]; });
      t.room.kernels.matmul(t.ask, t.words, 0, t.answer, group.length, dim, common);
      group.forEach((_, i) => {
        const row = all.subarray(t.answer / 4 + i * common, t.answer / 4 + (i + 1) * common);
        found[i].promotes = largest(row, limit, this.isWord).map(this.word);
        found[i].suppresses = largest(row.map((value) => -value), limit, this.isWord).map(this.word);
      });
      out.push(...found);
    }
    return out;
  }

  /**
   * The direction in the final stream that raises a word's score over the average
   * word's, with the final norm's rescaling at this state held fixed. A state's dot
   * product with it is that score, so anything added to the stream has an exact share.
   */
  async towards(word: number, state: Float32Array): Promise<Float32Array> {
    const t = await (this.tables ??= this.prepare());
    const dim = this.spec.hiddenSize;
    const all = new Float32Array(t.room.memory.buffer);
    const { weight } = this.weights.finalNorm;
    const { scale } = this.settle(state);
    const direction = Float32Array.from({ length: dim }, (_, d) => (all[t.words / 4 + word * dim + d] - t.meanWord[d]) * weight[d] * scale);
    if (this.spec.norm !== 'rms') {
      // Subtracting the state's mean is the same as subtracting the direction's.
      const mean = direction.reduce((a, b) => a + b, 0) / dim;
      for (let d = 0; d < dim; d++) direction[d] -= mean;
    }
    return direction;
  }

  /** How far one unit of each neuron's activation moves the stream along each direction: directions × neurons. */
  async writesAlong(directions: Float32Array[], visit: (index: number, along: Float32Array) => void): Promise<void> {
    const t = await (this.tables ??= this.prepare());
    const dim = this.spec.hiddenSize;
    const count = this.spec.layerCount * this.spec.intermediateSize;
    const all = new Float32Array(t.room.memory.buffer);
    for (let first = 0; first < directions.length; first += BATCH) {
      const group = directions.slice(first, first + BATCH);
      group.forEach((direction, i) => all.set(direction, t.ask / 4 + i * dim));
      t.room.kernels.matmul(t.ask, t.writes, 0, t.answer, group.length, dim, count);
      group.forEach((_, i) => visit(first + i, all.slice(t.answer / 4 + i * count, t.answer / 4 + (i + 1) * count).map((value, n) => value * t.writeNorms[n])));
    }
  }

  private settle(state: Float32Array) {
    const dim = this.spec.hiddenSize;
    const mean = this.spec.norm === 'rms' ? 0 : state.reduce((a, b) => a + b, 0) / dim;
    return { mean, scale: 1 / Math.sqrt(state.reduce((a, b) => a + (b - mean) ** 2, 0) / dim + this.spec.normEps) };
  }

  /** The model's full next-word probabilities, one row at a time, from its final states. */
  async guess(hidden: Float32Array, visit: (row: number, chances: Float32Array) => void): Promise<void> {
    const t = await (this.tables ??= this.prepare());
    const dim = this.spec.hiddenSize;
    const all = new Float32Array(t.room.memory.buffer);
    const { weight, bias } = this.weights.finalNorm;
    const rows = hidden.length / dim;
    for (let first = 0; first < rows; first += BATCH) {
      const count = Math.min(BATCH, rows - first);
      for (let r = 0; r < count; r++) {
        const x = hidden.subarray((first + r) * dim, (first + r + 1) * dim);
        const { mean, scale } = this.settle(x);
        for (let d = 0; d < dim; d++) all[t.ask / 4 + r * dim + d] = (x[d] - mean) * scale * weight[d] + (bias?.[d] ?? 0);
      }
      t.room.kernels.matmul(t.ask, t.words, 0, t.answer, count, dim, t.wordCount);
      for (let r = 0; r < count; r++) {
        const row = all.slice(t.answer / 4 + r * t.wordCount, t.answer / 4 + (r + 1) * t.wordCount);
        const high = row.reduce((a, b) => Math.max(a, b), -Infinity);
        let total = 0;
        for (let i = 0; i < row.length; i++) total += row[i] = Math.exp(row[i] - high);
        for (let i = 0; i < row.length; i++) row[i] /= total;
        visit(first + r, row);
      }
    }
  }

  /** The likeliest next words, as readers would see them. */
  top(chances: Float32Array, limit = 5): Array<{ id: number; word: string; p: number }> {
    return largest(chances, limit, () => true).map((id) => ({ id, word: this.word(id), p: chances[id] }));
  }

  best(values: Float32Array, limit: number): string[] {
    return largest(values, limit, (id) => values[id] > 0 && this.isWord(id)).map(this.word);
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
