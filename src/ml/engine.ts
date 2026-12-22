import type { ModelSpec } from '../types';
import { tableRow, type Weights } from './model';

/** Longest single sentence. Attention keeps its scores in fixed-size shader memory. */
export const MAX_TOKENS = 128;
/** Rows processed together: large enough to keep a GPU busy, small enough for its buffers. */
const MAX_ROWS = 512;

/**
 * Many sentences laid end to end, one row per token. `start` is the row where
 * each token's own sentence begins, which is all attention needs to keep them apart.
 */
export interface Batch {
  rows: number;
  start: Uint32Array;
  hidden: Float32Array<ArrayBuffer>;
}

export interface Captured {
  /** captured rows × neurons */
  activations: Float32Array;
  /** captured rows × hidden size: the residual stream after the last layer. */
  hidden: Float32Array;
}

/** Neurons held at a fixed value, so the rest of the model runs as if they had nothing to say. */
export interface Silence { mask: Uint8Array; value: Float32Array }

export interface Engine {
  readonly backend: 'webgpu' | 'cpu';
  run(batch: Batch, capture: number[], options?: { onLayer?: (layer: number) => void; silence?: Silence }): Promise<Captured>;
}

export function makeBatch(spec: ModelSpec, weights: Weights, sentences: number[][]): Batch {
  const rows = sentences.reduce((sum, ids) => sum + ids.length, 0);
  // Kernels work in blocks of four rows.
  const hidden = new Float32Array(Math.ceil(rows / 4) * 4 * spec.hiddenSize);
  const start = new Uint32Array(Math.ceil(rows / 4) * 4);
  for (let row = rows; row < start.length; row++) start[row] = row;
  let row = 0;
  for (const ids of sentences) {
    const first = row;
    ids.forEach((id, position) => {
      if (id >= weights.embeddings.shape[0]) throw new Error('The tokenizer doesn’t match this model: it produced a token the model has no entry for');
      hidden.set(tableRow(weights.embeddings, id), row * spec.hiddenSize);
      if (weights.positions) {
        const offset = tableRow(weights.positions, position + spec.positionOffset);
        for (let d = 0; d < spec.hiddenSize; d++) hidden[row * spec.hiddenSize + d] += offset[d];
      }
      start[row++] = first;
    });
  }
  return { rows, start, hidden };
}

/** Runs sentences in as few passes as fit, capturing the last token of each, or every token. */
export async function runSentences(
  spec: ModelSpec, weights: Weights, engine: Engine, sentences: number[][],
  options: { everyToken?: boolean; onProgress?: (fraction: number) => void; silence?: Silence } = {},
): Promise<Captured> {
  const groups: number[][][] = [];
  let room = 0;
  for (const ids of sentences) {
    if (ids.length > room) {
      groups.push([]);
      room = MAX_ROWS;
    }
    groups[groups.length - 1].push(ids);
    room -= ids.length;
  }
  const neurons = spec.layerCount * spec.intermediateSize;
  const captured = options.everyToken ? sentences.reduce((sum, ids) => sum + ids.length, 0) : sentences.length;
  const out: Captured = { activations: new Float32Array(captured * neurons), hidden: new Float32Array(captured * spec.hiddenSize) };
  let at = 0;
  for (const [g, group] of groups.entries()) {
    const rows: number[] = [];
    let end = 0;
    for (const ids of group) {
      if (options.everyToken) for (let i = 0; i < ids.length; i++) rows.push(end + i);
      end += ids.length;
      if (!options.everyToken) rows.push(end - 1);
    }
    const part = await engine.run(makeBatch(spec, weights, group), rows, {
      silence: options.silence,
      onLayer: options.onProgress && ((layer) => options.onProgress!((g + (layer + 1) / spec.layerCount) / groups.length)),
    });
    out.activations.set(part.activations, at * neurons);
    out.hidden.set(part.hidden, at * spec.hiddenSize);
    at += rows.length;
  }
  return out;
}
