import type { ModelSpec } from '../types';
import { MAX_TOKENS, type Batch, type Captured, type Engine, type Silence } from './engine';
import { KERNELS } from './kernels.wasm';
import type { Matrix, Norm, Weights } from './model';

type Kernel = (...args: number[]) => void;
export type Kernels = Record<'half_to_float' | 'bfloat_to_float' | 'transpose' | 'matmul' | 'norm' | 'add' | 'rotary' | 'attention' | 'activate', Kernel>;

export const ACTIVATION_MODE = { 'gelu-new': 0, gelu: 1, relu: 2, silu: 3 } as const;

/** Cosine and sine tables for rotary positions: positions × half the rotated width. */
export function rotaryTables(rotary: { dims: number; theta: number }, positions: number) {
  const half = rotary.dims / 2;
  const cosine = new Float32Array(positions * half);
  const sine = new Float32Array(positions * half);
  for (let p = 0; p < positions; p++) {
    for (let i = 0; i < half; i++) {
      const angle = p / rotary.theta ** ((2 * i) / rotary.dims);
      cosine[p * half + i] = Math.cos(angle);
      sine[p * half + i] = Math.sin(angle);
    }
  }
  return { half, cosine, sine };
}

export function openKernels(): { memory: WebAssembly.Memory; kernels: Kernels } {
  const memory = new WebAssembly.Memory({ initial: 16 });
  const bytes = Uint8Array.from(atob(KERNELS), (char) => char.charCodeAt(0));
  const { exports } = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } });
  return { memory, kernels: exports as unknown as Kernels };
}

/** The low 128 KB of kernel memory hold the compiler's own stack. */
export const KERNEL_BASE = 1 << 17;

/**
 * Watches a run from the inside. The arrays are live kernel memory, so copy what you keep.
 * `stream` is the residual stream entering a layer, with one extra call after the last.
 */
export interface Probe {
  stream(layer: number, rows: Float32Array): void;
  /** Queries, keys and values, positions applied. */
  qkv(layer: number, rows: Float32Array): void;
  /** What every head read, before it is mixed back into the stream. */
  heads(layer: number, rows: Float32Array): void;
}

/** Runs on the processor with SIMD. Used where WebGPU is missing, and as the reference in tests. */
export class CpuEngine implements Engine {
  readonly backend = 'cpu' as const;
  private room = openKernels();

  constructor(private spec: ModelSpec, private weights: Weights) {}

  async run(batch: Batch, capture: number[], { onLayer, silence, probe }: { onLayer?: (layer: number) => void; silence?: Silence; probe?: Probe } = {}): Promise<Captured> {
    const { spec, room: { kernels, memory } } = this;
    const { rows } = batch;
    const { hiddenSize: dim, intermediateSize: inter, headCount, kvHeadCount, headDim, qkv } = spec;
    const attentionWidth = headCount * headDim;
    const upWidth = inter * (spec.gated ? 2 : 1);
    const largest = Math.max(...Object.values(this.weights.layers[0]).filter((m) => 'inputs' in m).map((m) => m.inputs * m.outputs));

    let top = KERNEL_BASE;
    const reserve = (floats: number) => { const at = top; top += Math.ceil(floats / 4) * 16; return at; };
    const x = reserve(rows * dim);
    const normed = reserve(rows * dim);
    const mixed = reserve(rows * Math.max(qkv.width, upWidth));
    const inner = reserve(rows * Math.max(attentionWidth, inter));
    const attended = reserve(rows * dim);
    const written = reserve(rows * dim);
    const start = reserve(rows);
    const scores = reserve(MAX_TOKENS);
    const small = reserve(Math.max(qkv.width, upWidth, dim) * 2);
    const matrix = reserve(largest);
    const staging = reserve(largest);
    const tables = spec.rotary && rotaryTables(spec.rotary, MAX_TOKENS);
    const cosine = tables ? reserve(tables.cosine.length) : 0;
    const sine = tables ? reserve(tables.sine.length) : 0;
    const missing = top - memory.buffer.byteLength;
    if (missing > 0) memory.grow(Math.ceil(missing / 65536));
    const f32 = new Float32Array(memory.buffer);
    const u8 = new Uint8Array(memory.buffer);

    f32.set(batch.hidden.subarray(0, rows * dim), x / 4);
    new Uint32Array(memory.buffer).set(batch.start.subarray(0, rows), start / 4);
    if (tables) {
      f32.set(tables.cosine, cosine / 4);
      f32.set(tables.sine, sine / 4);
    }

    const multiply = (input: number, m: Matrix, output: number) => {
      const n = m.inputs * m.outputs;
      const straight = m.order === 'output-rows';
      if (m.dtype === 'F32') {
        u8.set(m.bytes, straight ? matrix : staging);
      } else {
        // Halves wait in the far end of the staging area while they are widened.
        const packed = staging + n * 2;
        u8.set(m.bytes, packed);
        (m.dtype === 'F16' ? kernels.half_to_float : kernels.bfloat_to_float)(packed, straight ? matrix : staging, n);
      }
      if (!straight) kernels.transpose(staging, matrix, m.inputs, m.outputs);
      if (m.bias) f32.set(m.bias, small / 4);
      kernels.matmul(input, matrix, m.bias ? small : 0, output, rows, m.inputs, m.outputs);
    };
    const normalise = (n: Norm) => {
      f32.set(n.weight, small / 4);
      if (n.bias) f32.set(n.bias, small / 4 + dim);
      kernels.norm(x, small, n.bias ? small + dim * 4 : 0, normed, rows, dim, spec.normEps, spec.norm === 'rms' ? 1 : 0);
    };

    const neurons = spec.layerCount * inter;
    const activations = new Float32Array(capture.length * neurons);
    for (const [index, layer] of this.weights.layers.entries()) {
      probe?.stream(index, f32.subarray(x / 4, x / 4 + rows * dim));
      normalise(layer.norm1);
      multiply(normed, layer.qkv, mixed);
      if (tables) {
        for (let h = 0; h < headCount; h++) kernels.rotary(mixed + h * qkv.qStride * 4, start, cosine, sine, rows, qkv.width, tables.half);
        for (let h = 0; h < kvHeadCount; h++) kernels.rotary(mixed + (qkv.kBase + h * qkv.kvStride) * 4, start, cosine, sine, rows, qkv.width, tables.half);
      }
      probe?.qkv(index, f32.subarray(mixed / 4, mixed / 4 + rows * qkv.width));
      for (let h = 0; h < headCount; h++) {
        const shared = Math.floor((h * kvHeadCount) / headCount) * qkv.kvStride;
        kernels.attention(mixed, start, inner + h * headDim * 4, scores, rows, qkv.width, h * qkv.qStride, qkv.kBase + shared, qkv.vBase + shared, headDim, attentionWidth, spec.scaleAttention ? 1 / Math.sqrt(headDim) : 1);
      }
      probe?.heads(index, f32.subarray(inner / 4, inner / 4 + rows * attentionWidth));
      multiply(inner, layer.attentionOut, attended);
      if (!spec.parallelResidual) kernels.add(x, attended, rows * dim);
      normalise(layer.norm2);
      multiply(normed, layer.up, mixed);
      kernels.activate(mixed, inner, rows, inter, ACTIVATION_MODE[spec.activation], spec.gated ? 1 : 0);
      if (silence) {
        for (let n = 0; n < inter; n++) {
          if (silence.mask[index * inter + n]) for (let row = 0; row < rows; row++) f32[inner / 4 + row * inter + n] = silence.value[index * inter + n];
        }
      }
      capture.forEach((row, i) => activations.set(f32.subarray(inner / 4 + row * inter, inner / 4 + (row + 1) * inter), i * neurons + index * inter));
      multiply(inner, layer.down, written);
      if (spec.parallelResidual) kernels.add(x, attended, rows * dim);
      kernels.add(x, written, rows * dim);
      onLayer?.(index);
    }
    probe?.stream(spec.layerCount, f32.subarray(x / 4, x / 4 + rows * dim));
    const hidden = new Float32Array(capture.length * dim);
    capture.forEach((row, i) => hidden.set(f32.subarray(x / 4 + row * dim, x / 4 + (row + 1) * dim), i * dim));
    return { activations, hidden };
  }
}
