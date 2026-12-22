import type { ModelSpec, TensorData } from '../types';

export interface RuntimeWeights {
  embeddings: Float32Array;
  positions?: Float32Array;
  finalNormWeight: Float32Array;
  finalNormBias?: Float32Array;
  unembedding?: Float32Array;
  layers: LayerWeights[];
}

export interface LayerWeights {
  ln1Weight: Float32Array;
  ln1Bias?: Float32Array;
  ln2Weight: Float32Array;
  ln2Bias?: Float32Array;
  qkvWeight: Float32Array;
  qkvBias?: Float32Array;
  attnOutWeight: Float32Array;
  attnOutBias?: Float32Array;
  fcWeight: Float32Array;
  fcBias?: Float32Array;
  downWeight: Float32Array;
  downBias?: Float32Array;
}

function required(tensors: Map<string, TensorData>, name: string): TensorData {
  const tensor = tensors.get(name);
  if (!tensor) throw new Error(`Missing weight ${name}`);
  return tensor;
}

function optional(tensors: Map<string, TensorData>, name: string): TensorData | undefined {
  return tensors.get(name);
}

function transpose2d(tensor: TensorData): Float32Array {
  if (tensor.shape.length !== 2) throw new Error(`Expected rank-2 tensor, got [${tensor.shape}]`);
  const [rows, cols] = tensor.shape;
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) out[c * rows + r] = tensor.data[r * cols + c];
  }
  return out;
}

function asInOut(tensor: TensorData, inputSize: number, outputSize: number, transposed: boolean): Float32Array {
  const [a, b] = tensor.shape;
  if (!transposed) {
    if (a !== inputSize || b !== outputSize) {
      throw new Error(`Expected weight shape [${inputSize}, ${outputSize}], got [${a}, ${b}]`);
    }
    return tensor.data;
  }
  if (a !== outputSize || b !== inputSize) {
    throw new Error(`Expected linear weight shape [${outputSize}, ${inputSize}], got [${a}, ${b}]`);
  }
  return transpose2d(tensor);
}

function configNumber(config: Record<string, unknown>, keys: string[], fallback?: number): number {
  for (const key of keys) {
    const value = config[key];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  if (fallback !== undefined) return fallback;
  throw new Error(`Missing numeric config field ${keys.join('/')}`);
}

export function detectArchitecture(config: Record<string, unknown>): 'gpt2' | 'gpt-neox' {
  const modelType = String(config.model_type ?? '').toLowerCase();
  if (modelType === 'gpt2') return 'gpt2';
  if (modelType === 'gpt_neox' || modelType === 'gpt-neox' || modelType === 'gptneox') return 'gpt-neox';
  throw new Error(`Unsupported model_type "${modelType || 'unknown'}". Neuron Atlas currently runs GPT-2 and GPT-NeoX decoder models.`);
}

export function modelSpecFromConfig(config: Record<string, unknown>, parameterCount: number, name: string): ModelSpec {
  const architecture = detectArchitecture(config);
  if (architecture === 'gpt2') {
    const hiddenSize = configNumber(config, ['n_embd', 'hidden_size']);
    const layerCount = configNumber(config, ['n_layer', 'num_hidden_layers']);
    const headCount = configNumber(config, ['n_head', 'num_attention_heads']);
    return {
      architecture,
      name,
      parameterCount,
      hiddenSize,
      layerCount,
      headCount,
      headDim: hiddenSize / headCount,
      intermediateSize: typeof config.n_inner === 'number' ? config.n_inner : hiddenSize * 4,
      vocabSize: configNumber(config, ['vocab_size']),
      maxSequence: configNumber(config, ['n_positions', 'max_position_embeddings'], 1024),
      activation: config.activation_function === 'gelu' ? 'gelu' : 'gelu-new',
      layerNormEps: configNumber(config, ['layer_norm_epsilon', 'layer_norm_eps'], 1e-5),
    };
  }
  const hiddenSize = configNumber(config, ['hidden_size']);
  const layerCount = configNumber(config, ['num_hidden_layers']);
  const headCount = configNumber(config, ['num_attention_heads']);
  const headDim = hiddenSize / headCount;
  const rotaryPct = typeof config.rotary_pct === 'number' ? config.rotary_pct : 0.25;
  return {
    architecture,
    name,
    parameterCount,
    hiddenSize,
    layerCount,
    headCount,
    headDim,
    intermediateSize: configNumber(config, ['intermediate_size'], hiddenSize * 4),
    vocabSize: configNumber(config, ['vocab_size']),
    maxSequence: configNumber(config, ['max_position_embeddings'], 2048),
    rotaryDim: Math.floor((typeof config.rotary_dim === 'number' ? config.rotary_dim : rotaryPct * headDim) / 2) * 2,
    parallelResidual: config.use_parallel_residual !== false,
    activation: config.hidden_act === 'gelu_new' ? 'gelu-new' : 'gelu',
    layerNormEps: configNumber(config, ['layer_norm_eps', 'layer_norm_epsilon'], 1e-5),
  };
}

export function arrangeWeights(spec: ModelSpec, tensors: Map<string, TensorData>): RuntimeWeights {
  if (spec.architecture === 'gpt2') return arrangeGpt2(spec, tensors);
  return arrangeNeoX(spec, tensors);
}

function arrangeGpt2(spec: ModelSpec, tensors: Map<string, TensorData>): RuntimeWeights {
  const prefix = tensors.has('h.0.ln_1.weight') ? '' : tensors.has('transformer.h.0.ln_1.weight') ? 'transformer.' : '';
  if (!tensors.has(`${prefix}h.0.ln_1.weight`)) throw new Error('Missing GPT-2 layer weights (expected h.0 or transformer.h.0)');
  const layers: LayerWeights[] = [];
  for (let i = 0; i < spec.layerCount; i++) {
    const base = `${prefix}h.${i}`;
    layers.push({
      ln1Weight: required(tensors, `${base}.ln_1.weight`).data,
      ln1Bias: required(tensors, `${base}.ln_1.bias`).data,
      ln2Weight: required(tensors, `${base}.ln_2.weight`).data,
      ln2Bias: required(tensors, `${base}.ln_2.bias`).data,
      qkvWeight: asInOut(required(tensors, `${base}.attn.c_attn.weight`), spec.hiddenSize, spec.hiddenSize * 3, false),
      qkvBias: required(tensors, `${base}.attn.c_attn.bias`).data,
      attnOutWeight: asInOut(required(tensors, `${base}.attn.c_proj.weight`), spec.hiddenSize, spec.hiddenSize, false),
      attnOutBias: required(tensors, `${base}.attn.c_proj.bias`).data,
      fcWeight: asInOut(required(tensors, `${base}.mlp.c_fc.weight`), spec.hiddenSize, spec.intermediateSize, false),
      fcBias: required(tensors, `${base}.mlp.c_fc.bias`).data,
      downWeight: asInOut(required(tensors, `${base}.mlp.c_proj.weight`), spec.intermediateSize, spec.hiddenSize, false),
      downBias: required(tensors, `${base}.mlp.c_proj.bias`).data,
    });
  }
  const lmHead = optional(tensors, 'lm_head.weight');
  const wte = required(tensors, `${prefix}wte.weight`);
  return {
    embeddings: wte.data,
    positions: required(tensors, `${prefix}wpe.weight`).data,
    finalNormWeight: required(tensors, `${prefix}ln_f.weight`).data,
    finalNormBias: required(tensors, `${prefix}ln_f.bias`).data,
    unembedding: lmHead?.data ?? wte.data,
    layers,
  };
}

function arrangeNeoX(spec: ModelSpec, tensors: Map<string, TensorData>): RuntimeWeights {
  const layers: LayerWeights[] = [];
  for (let i = 0; i < spec.layerCount; i++) {
    const base = `gpt_neox.layers.${i}`;
    layers.push({
      ln1Weight: required(tensors, `${base}.input_layernorm.weight`).data,
      ln1Bias: optional(tensors, `${base}.input_layernorm.bias`)?.data,
      ln2Weight: required(tensors, `${base}.post_attention_layernorm.weight`).data,
      ln2Bias: optional(tensors, `${base}.post_attention_layernorm.bias`)?.data,
      qkvWeight: asInOut(required(tensors, `${base}.attention.query_key_value.weight`), spec.hiddenSize, spec.hiddenSize * 3, true),
      qkvBias: required(tensors, `${base}.attention.query_key_value.bias`).data,
      attnOutWeight: asInOut(required(tensors, `${base}.attention.dense.weight`), spec.hiddenSize, spec.hiddenSize, true),
      attnOutBias: required(tensors, `${base}.attention.dense.bias`).data,
      fcWeight: asInOut(required(tensors, `${base}.mlp.dense_h_to_4h.weight`), spec.hiddenSize, spec.intermediateSize, true),
      fcBias: required(tensors, `${base}.mlp.dense_h_to_4h.bias`).data,
      downWeight: asInOut(required(tensors, `${base}.mlp.dense_4h_to_h.weight`), spec.intermediateSize, spec.hiddenSize, true),
      downBias: required(tensors, `${base}.mlp.dense_4h_to_h.bias`).data,
    });
  }
  return {
    embeddings: required(tensors, 'gpt_neox.embed_in.weight').data,
    finalNormWeight: required(tensors, 'gpt_neox.final_layer_norm.weight').data,
    finalNormBias: optional(tensors, 'gpt_neox.final_layer_norm.bias')?.data,
    unembedding: optional(tensors, 'embed_out.weight')?.data,
    layers,
  };
}
