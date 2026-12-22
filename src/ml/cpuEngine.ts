import type { ModelSpec } from '../types';
import type { RuntimeWeights } from './model';

export interface ForwardCapture {
  activations: Float32Array;
  /** Activations at every token, `sequenceLength × neuronCount`. Only present when requested. */
  tokenActivations?: Float32Array;
  finalHidden: Float32Array;
  sequenceLength: number;
}

function zeros(n: number): Float32Array {
  return new Float32Array(n);
}

export function geluNew(x: number): number {
  const x3 = x * x * x;
  return 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x3)));
}

export function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const polynomial = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sign * (1 - polynomial * Math.exp(-ax * ax));
}

export function geluExact(x: number): number {
  return 0.5 * x * (1 + erfApprox(x / Math.SQRT2));
}

export function layerNormRows(input: Float32Array, weight: Float32Array, bias: Float32Array | undefined, rows: number, dim: number, eps: number, output: Float32Array): void {
  for (let r = 0; r < rows; r++) {
    const base = r * dim;
    let sum = 0;
    for (let i = 0; i < dim; i++) sum += input[base + i];
    const mean = sum / dim;
    let variance = 0;
    for (let i = 0; i < dim; i++) {
      const centered = input[base + i] - mean;
      variance += centered * centered;
    }
    const inv = 1 / Math.sqrt(variance / dim + eps);
    for (let i = 0; i < dim; i++) {
      output[base + i] = (input[base + i] - mean) * inv * weight[i] + (bias?.[i] ?? 0);
    }
  }
}

export function matmulRows(input: Float32Array, weightInOut: Float32Array, bias: Float32Array | undefined, rows: number, inputDim: number, outputDim: number, output: Float32Array): void {
  for (let i = 0; i < rows * outputDim; i++) output[i] = 0;
  for (let r = 0; r < rows; r++) {
    const rowBase = r * inputDim;
    const outBase = r * outputDim;
    if (bias) {
      for (let n = 0; n < outputDim; n++) output[outBase + n] = bias[n];
    }
    for (let k = 0; k < inputDim; k++) {
      const a = input[rowBase + k];
      if (a === 0) continue;
      const weightBase = k * outputDim;
      for (let n = 0; n < outputDim; n++) {
        output[outBase + n] += a * weightInOut[weightBase + n];
      }
    }
  }
}

export function addRows(input: Float32Array, addend: Float32Array, count: number): void {
  for (let i = 0; i < count; i++) input[i] += addend[i];
}

export class CpuTransformerEngine {
  readonly backend = 'cpu' as const;

  constructor(private spec: ModelSpec, private weights: RuntimeWeights) {}

  forward(inputIds: number[], captureTokens = false): ForwardCapture {
    const seq = inputIds.length;
    const { hiddenSize: dim, intermediateSize: inter, layerCount, headCount, headDim } = this.spec;
    if (this.spec.architecture === 'gpt2' && seq > (this.weights.positions?.length ?? 0) / dim) {
      throw new Error(`Sequence length ${seq} exceeds learned position table`);
    }

    const x = zeros(seq * dim);
    for (let row = 0; row < seq; row++) {
      const token = inputIds[row];
      const embBase = token * dim;
      const posBase = row * dim;
      for (let d = 0; d < dim; d++) {
        x[row * dim + d] = this.weights.embeddings[embBase + d] + (this.weights.positions ? this.weights.positions[posBase + d] : 0);
      }
    }

    const norm = zeros(seq * dim);
    const qkv = zeros(seq * dim * 3);
    const q = zeros(headCount * seq * headDim);
    const k = zeros(headCount * seq * headDim);
    const v = zeros(headCount * seq * headDim);
    const attn = zeros(seq * dim);
    const proj = zeros(seq * dim);
    const fc = zeros(seq * inter);
    const mlp = zeros(seq * dim);
    const activations = new Float32Array(layerCount * inter);
    const tokenActivations = captureTokens ? new Float32Array(seq * layerCount * inter) : undefined;
    const rotaryDim = this.spec.rotaryDim ?? 0;
    const rotaryHalf = rotaryDim / 2;

    const unpackQkv = () => {
      for (let row = 0; row < seq; row++) {
        for (let h = 0; h < headCount; h++) {
          for (let d = 0; d < headDim; d++) {
            const dst = (h * seq + row) * headDim + d;
            if (this.spec.architecture === 'gpt2') {
              const base = row * dim * 3 + h * headDim + d;
              q[dst] = qkv[base];
              k[dst] = qkv[dim + base];
              v[dst] = qkv[dim * 2 + base];
            } else {
              const base = row * dim * 3 + h * headDim * 3 + d;
              q[dst] = qkv[base];
              k[dst] = qkv[headDim + base];
              v[dst] = qkv[headDim * 2 + base];
            }
          }
        }
      }
    };

    const applyRotary = () => {
      if (!rotaryDim) return;
      for (let h = 0; h < headCount; h++) {
        for (let row = 0; row < seq; row++) {
          const base = (h * seq + row) * headDim;
          for (let i = 0; i < rotaryHalf; i++) {
            const angle = row / Math.pow(10000, (2 * i) / rotaryDim);
            const cos = Math.cos(angle);
            const sin = Math.sin(angle);
            const qi = base + i;
            const qj = base + i + rotaryHalf;
            const q1 = q[qi];
            const q2 = q[qj];
            q[qi] = q1 * cos - q2 * sin;
            q[qj] = q2 * cos + q1 * sin;
            const ki = base + i;
            const kj = base + i + rotaryHalf;
            const k1 = k[ki];
            const k2 = k[kj];
            k[ki] = k1 * cos - k2 * sin;
            k[kj] = k2 * cos + k1 * sin;
          }
        }
      }
    };

    const attend = () => {
      attn.fill(0);
      const scale = 1 / Math.sqrt(headDim);
      const scores = new Float32Array(seq);
      for (let h = 0; h < headCount; h++) {
        for (let row = 0; row < seq; row++) {
          let max = -Infinity;
          const qBase = (h * seq + row) * headDim;
          for (let key = 0; key <= row; key++) {
            const kBase = (h * seq + key) * headDim;
            let dot = 0;
            for (let d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
            scores[key] = dot * scale;
            if (scores[key] > max) max = scores[key];
          }
          let total = 0;
          for (let key = 0; key <= row; key++) {
            scores[key] = Math.exp(scores[key] - max);
            total += scores[key];
          }
          const invTotal = 1 / total;
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let key = 0; key <= row; key++) {
              acc += scores[key] * invTotal * v[(h * seq + key) * headDim + d];
            }
            attn[row * dim + h * headDim + d] = acc;
          }
        }
      }
    };

    const attentionPath = () => {
      matmulRows(norm, this.weights.layers[layer].qkvWeight, this.weights.layers[layer].qkvBias, seq, dim, dim * 3, qkv);
      unpackQkv();
      applyRotary();
      attend();
      matmulRows(attn, this.weights.layers[layer].attnOutWeight, this.weights.layers[layer].attnOutBias, seq, dim, dim, proj);
    };

    const mlpPath = () => {
      matmulRows(norm, this.weights.layers[layer].fcWeight, this.weights.layers[layer].fcBias, seq, dim, inter, fc);
      const activation = this.spec.activation === 'gelu' ? geluExact : geluNew;
      for (let i = 0; i < seq * inter; i++) fc[i] = activation(fc[i]);
      const finalBase = (seq - 1) * inter;
      activations.set(fc.subarray(finalBase, finalBase + inter), layer * inter);
      if (tokenActivations) {
        for (let row = 0; row < seq; row++) {
          tokenActivations.set(fc.subarray(row * inter, (row + 1) * inter), (row * layerCount + layer) * inter);
        }
      }
      matmulRows(fc, this.weights.layers[layer].downWeight, this.weights.layers[layer].downBias, seq, inter, dim, mlp);
    };

    let layer = 0;
    for (; layer < layerCount; layer++) {
      const weights = this.weights.layers[layer];
      if (this.spec.parallelResidual) {
        layerNormRows(x, weights.ln1Weight, weights.ln1Bias, seq, dim, this.spec.layerNormEps, norm);
        attentionPath();
        const attentionProj = proj.slice();
        layerNormRows(x, weights.ln2Weight, weights.ln2Bias, seq, dim, this.spec.layerNormEps, norm);
        mlpPath();
        addRows(x, attentionProj, seq * dim);
        addRows(x, mlp, seq * dim);
      } else {
        layerNormRows(x, weights.ln1Weight, weights.ln1Bias, seq, dim, this.spec.layerNormEps, norm);
        attentionPath();
        addRows(x, proj, seq * dim);
        layerNormRows(x, weights.ln2Weight, weights.ln2Bias, seq, dim, this.spec.layerNormEps, norm);
        mlpPath();
        addRows(x, mlp, seq * dim);
      }
    }

    const finalHidden = new Float32Array(dim);
    const finalBase = (seq - 1) * dim;
    for (let d = 0; d < dim; d++) finalHidden[d] = x[finalBase + d];
    return { activations, tokenActivations, finalHidden, sequenceLength: seq };
  }
}
