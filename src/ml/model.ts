import type { ModelSpec } from '../types';
import { toFloat32, type Checkpoint, type RawTensor } from './checkpoint';

/** A weight matrix left in the bytes it was stored in; engines decode it as they multiply. */
export interface Matrix {
  dtype: 'F32' | 'F16' | 'BF16';
  bytes: Uint8Array;
  inputs: number;
  outputs: number;
  /** Which axis is contiguous: PyTorch Linear stores each output's row, GPT-2 each input's. */
  order: 'output-rows' | 'input-rows';
  bias?: Float32Array;
}

export interface Norm { weight: Float32Array; bias?: Float32Array }

export interface LayerWeights {
  norm1: Norm;
  norm2: Norm;
  qkv: Matrix;
  attentionOut: Matrix;
  /** Produces the MLP hidden layer. For gated MLPs, the gates followed by the values. */
  up: Matrix;
  /** Each neuron's write into the residual stream. */
  down: Matrix;
}

export interface Weights {
  embeddings: RawTensor;
  positions?: RawTensor;
  finalNorm: Norm;
  /** Name of the output matrix, fetched only when tokens are asked for. Tied models reuse the embeddings. */
  unembedding: string;
  tied: boolean;
  layers: LayerWeights[];
}

type Config = Record<string, unknown>;

function num(config: Config, keys: string[], fallback?: number): number {
  for (const key of keys) {
    const value = config[key];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  if (fallback !== undefined) return fallback;
  throw new Error(`The model’s config.json has no ${keys[0]}`);
}

const ACTIVATIONS: Record<string, ModelSpec['activation']> = {
  gelu: 'gelu', gelu_new: 'gelu-new', gelu_fast: 'gelu-new', gelu_pytorch_tanh: 'gelu-new', relu: 'relu', silu: 'silu', swish: 'silu',
};

export const SUPPORTED = 'GPT-2, GPT-NeoX (Pythia), GPT-Neo (TinyStories), OPT, Llama (SmolLM), Mistral and Qwen2';

interface Names { norm1: string; norm2: string; qkv: string[]; attentionOut: string; up: string[]; down: string }

/** The three layouts attention projections come in. Offsets are within one row of the combined q, k, v output. */
function attentionLayout(kind: 'gpt2' | 'neox' | 'separate', heads: number, kvHeads: number, headDim: number): ModelSpec['qkv'] {
  if (kind === 'neox') return { width: heads * headDim * 3, qStride: headDim * 3, kBase: headDim, vBase: headDim * 2, kvStride: headDim * 3 };
  const q = heads * headDim;
  const kv = kvHeads * headDim;
  return { width: q + 2 * kv, qStride: headDim, kBase: q, vBase: q + kv, kvStride: headDim };
}

export function modelSpecFromConfig(config: Config, parameterCount: number, name: string): ModelSpec {
  const type = String(config.model_type ?? '').toLowerCase().replace('gptneox', 'gpt_neox');
  const hiddenSize = num(config, ['hidden_size', 'n_embd']);
  const headCount = num(config, ['num_attention_heads', 'n_head', 'num_heads']);
  const wanted = String(config.hidden_act ?? config.activation_function ?? '');
  const headDim = num(config, ['head_dim'], hiddenSize / headCount);
  const shared = {
    architecture: type,
    name,
    parameterCount,
    hiddenSize,
    layerCount: num(config, ['num_hidden_layers', 'n_layer', 'num_layers']),
    headCount,
    kvHeadCount: headCount,
    headDim,
    vocabSize: num(config, ['vocab_size']),
    maxSequence: num(config, ['max_position_embeddings', 'n_positions'], 2048),
    norm: 'layer' as const,
    normEps: num(config, ['layer_norm_epsilon', 'layer_norm_eps', 'rms_norm_eps'], 1e-5),
    gated: false,
    parallelResidual: false,
    positionOffset: 0,
    scaleAttention: true,
  };
  const activation = (fallback: string) => {
    const found = ACTIVATIONS[wanted || fallback];
    if (!found) throw new Error(`This model uses the activation “${wanted}”, which isn’t supported yet`);
    return found;
  };

  switch (type) {
    case 'gpt2':
      return { ...shared, intermediateSize: num(config, ['n_inner'], hiddenSize * 4), activation: activation('gelu_new'), qkv: attentionLayout('gpt2', headCount, headCount, headDim) };
    case 'gpt_neox':
      return {
        ...shared,
        intermediateSize: num(config, ['intermediate_size'], hiddenSize * 4),
        activation: activation('gelu'),
        parallelResidual: config.use_parallel_residual !== false,
        rotary: { dims: Math.floor(num(config, ['rotary_pct', 'partial_rotary_factor'], 0.25) * headDim), theta: num(config, ['rotary_emb_base', 'rope_theta'], 10000) },
        qkv: attentionLayout('neox', headCount, headCount, headDim),
      };
    case 'gpt_neo':
      return {
        ...shared,
        intermediateSize: num(config, ['intermediate_size'], hiddenSize * 4),
        activation: activation('gelu_new'),
        scaleAttention: false,
        qkv: attentionLayout('separate', headCount, headCount, headDim),
      };
    case 'opt':
      if (config.do_layer_norm_before === false || num(config, ['word_embed_proj_dim'], hiddenSize) !== hiddenSize) {
        throw new Error('This OPT variant (such as opt-350m) uses a different layer order and isn’t supported. opt-125m works.');
      }
      return { ...shared, intermediateSize: num(config, ['ffn_dim']), activation: activation('relu'), positionOffset: 2, qkv: attentionLayout('separate', headCount, headCount, headDim) };
    case 'llama': case 'mistral': case 'qwen2': {
      const kvHeadCount = num(config, ['num_key_value_heads'], headCount);
      const scaling = config.rope_scaling as { rope_type?: string; type?: string } | null | undefined;
      const kind = scaling?.rope_type ?? scaling?.type ?? 'default';
      if (kind !== 'default') throw new Error(`This model stretches its position encoding (“${kind}”), which isn’t supported yet`);
      return {
        ...shared,
        kvHeadCount,
        intermediateSize: num(config, ['intermediate_size']),
        activation: activation('silu'),
        gated: true,
        norm: 'rms',
        normEps: num(config, ['rms_norm_eps'], 1e-6),
        rotary: { dims: headDim, theta: num(config, ['rope_theta'], num((config.rope_parameters ?? {}) as Config, ['rope_theta'], 10000)) },
        qkv: attentionLayout('separate', headCount, kvHeadCount, headDim),
      };
    }
    default:
      throw new Error(`“${type || 'Unknown'}” models aren’t supported yet. Neuron Atlas runs ${SUPPORTED}.`);
  }
}

function namesFor(spec: ModelSpec, entries: ReadonlyMap<string, unknown>) {
  const has = (name: string) => entries.has(name);
  const prefixOf = (probe: string, options: string[]) => {
    const found = options.find((option) => has(option + probe));
    if (found === undefined) throw new Error(`These weights don’t match the model’s config.json: ${probe} is missing`);
    return found;
  };
  let layer: (i: number) => Names;
  let embeddings: string;
  let positions: string | undefined;
  let finalNorm: string;
  let output = 'lm_head.weight';
  const separate = (base: string) => ['q', 'k', 'v'].map((part) => `${base}.${part}_proj`);

  switch (spec.architecture) {
    case 'gpt2': {
      const p = prefixOf('wte.weight', ['', 'transformer.']);
      [embeddings, positions, finalNorm] = [`${p}wte.weight`, `${p}wpe.weight`, `${p}ln_f`];
      layer = (i) => { const b = `${p}h.${i}.`; return { norm1: `${b}ln_1`, norm2: `${b}ln_2`, qkv: [`${b}attn.c_attn`], attentionOut: `${b}attn.c_proj`, up: [`${b}mlp.c_fc`], down: `${b}mlp.c_proj` }; };
      break;
    }
    case 'gpt_neox': {
      const p = prefixOf('embed_in.weight', ['gpt_neox.', '']);
      [embeddings, finalNorm, output] = [`${p}embed_in.weight`, `${p}final_layer_norm`, 'embed_out.weight'];
      layer = (i) => { const b = `${p}layers.${i}.`; return { norm1: `${b}input_layernorm`, norm2: `${b}post_attention_layernorm`, qkv: [`${b}attention.query_key_value`], attentionOut: `${b}attention.dense`, up: [`${b}mlp.dense_h_to_4h`], down: `${b}mlp.dense_4h_to_h` }; };
      break;
    }
    case 'gpt_neo': {
      const p = prefixOf('wte.weight', ['transformer.', '']);
      [embeddings, positions, finalNorm] = [`${p}wte.weight`, `${p}wpe.weight`, `${p}ln_f`];
      layer = (i) => { const b = `${p}h.${i}.`; return { norm1: `${b}ln_1`, norm2: `${b}ln_2`, qkv: separate(`${b}attn.attention`), attentionOut: `${b}attn.attention.out_proj`, up: [`${b}mlp.c_fc`], down: `${b}mlp.c_proj` }; };
      break;
    }
    case 'opt': {
      const p = prefixOf('embed_tokens.weight', ['model.decoder.', 'decoder.', '']);
      [embeddings, positions, finalNorm] = [`${p}embed_tokens.weight`, `${p}embed_positions.weight`, `${p}final_layer_norm`];
      layer = (i) => { const b = `${p}layers.${i}.`; return { norm1: `${b}self_attn_layer_norm`, norm2: `${b}final_layer_norm`, qkv: separate(`${b}self_attn`), attentionOut: `${b}self_attn.out_proj`, up: [`${b}fc1`], down: `${b}fc2` }; };
      break;
    }
    default: {
      const p = prefixOf('embed_tokens.weight', ['model.', '']);
      [embeddings, finalNorm] = [`${p}embed_tokens.weight`, `${p}norm`];
      layer = (i) => { const b = `${p}layers.${i}.`; return { norm1: `${b}input_layernorm`, norm2: `${b}post_attention_layernorm`, qkv: separate(`${b}self_attn`), attentionOut: `${b}self_attn.o_proj`, up: [`${b}mlp.gate_proj`, `${b}mlp.up_proj`], down: `${b}mlp.down_proj` }; };
    }
  }
  return { layer, embeddings, positions, finalNorm, unembedding: has(output) ? output : embeddings };
}

function join(parts: Uint8Array[]): Uint8Array {
  if (parts.length === 1) return parts[0];
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** Downloads only the weights the analysis uses, and describes them without converting anything. */
export async function loadWeights(spec: ModelSpec, checkpoint: Checkpoint, onProgress?: (received: number, total: number) => void): Promise<Weights> {
  const { entries } = checkpoint;
  const names = namesFor(spec, entries);
  const layers = Array.from({ length: spec.layerCount }, (_, i) => names.layer(i));
  const wanted = [names.embeddings, `${names.finalNorm}.weight`, `${names.finalNorm}.bias`];
  if (names.positions) wanted.push(names.positions);
  for (const layer of layers) {
    for (const base of [layer.norm1, layer.norm2, ...layer.qkv, layer.attentionOut, ...layer.up, layer.down]) wanted.push(`${base}.weight`, `${base}.bias`);
  }
  const raw = await checkpoint.fetch(wanted.filter((name) => !name.endsWith('.bias') || entries.has(name)), onProgress);

  const norm = (base: string): Norm => {
    const bias = raw.get(`${base}.bias`);
    return { weight: toFloat32(raw.get(`${base}.weight`)!), bias: bias && toFloat32(bias) };
  };
  const matrix = (bases: string[], inputs: number, outputs: number): Matrix => {
    const parts = bases.map((base) => raw.get(`${base}.weight`)!);
    const order = spec.architecture === 'gpt2' ? 'input-rows' : 'output-rows';
    const rows = parts.reduce((sum, part) => sum + part.shape[0], 0);
    const [found, other] = order === 'output-rows' ? [rows, parts[0].shape[1]] : [parts[0].shape[1], rows];
    if (found !== outputs || other !== inputs) throw new Error(`${bases[0]} is ${other} × ${found}, but config.json says ${inputs} × ${outputs}`);
    const native = parts.every((part) => part.dtype === parts[0].dtype) && ['F32', 'F16', 'BF16'].includes(parts[0].dtype);
    const biases = bases.map((base) => raw.get(`${base}.bias`));
    let bias: Float32Array | undefined;
    if (biases.some(Boolean)) {
      bias = new Float32Array(outputs);
      let at = 0;
      biases.forEach((part, i) => {
        if (part) bias!.set(toFloat32(part), at);
        at += parts[i].shape[0] === outputs || parts.length > 1 ? parts[i].shape[0] : outputs;
      });
    }
    return {
      dtype: native ? parts[0].dtype as Matrix['dtype'] : 'F32',
      bytes: join(native ? parts.map((part) => part.bytes) : parts.map((part) => new Uint8Array(toFloat32(part).buffer))),
      inputs, outputs, order, bias,
    };
  };

  const { hiddenSize, intermediateSize, headCount, headDim } = spec;
  return {
    embeddings: raw.get(names.embeddings)!,
    positions: names.positions ? raw.get(names.positions) : undefined,
    finalNorm: norm(names.finalNorm),
    unembedding: names.unembedding,
    tied: names.unembedding === names.embeddings,
    layers: layers.map((layer) => ({
      norm1: norm(layer.norm1),
      norm2: norm(layer.norm2),
      qkv: matrix(layer.qkv, hiddenSize, spec.qkv.width),
      attentionOut: matrix([layer.attentionOut], headCount * headDim, hiddenSize),
      up: matrix(layer.up, hiddenSize, intermediateSize * (spec.gated ? 2 : 1)),
      down: matrix([layer.down], intermediateSize, hiddenSize),
    })),
  };
}

/** One row of a stored table, as numbers. */
export function tableRow(table: RawTensor, row: number): Float32Array {
  const width = table.shape[1];
  const each = table.bytes.length / table.shape[0];
  return toFloat32({ dtype: table.dtype, shape: [width], bytes: table.bytes.subarray(row * each, (row + 1) * each) });
}
