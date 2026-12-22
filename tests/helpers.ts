/** Builds model files in memory, so loading, layout and inference are tested through the real path. */
export type Family = 'gpt2' | 'gpt_neox' | 'gpt_neo' | 'opt' | 'llama';

const DIM = 8;
const INNER = 16;

export function config(type: Family): Record<string, unknown> {
  const shared = { model_type: type, hidden_size: DIM, num_attention_heads: 2, num_hidden_layers: 2, vocab_size: 24, max_position_embeddings: 32 };
  return {
    gpt2: { model_type: type, n_embd: DIM, n_layer: 2, n_head: 2, n_inner: INNER, vocab_size: 24, n_positions: 32 },
    gpt_neox: { ...shared, intermediate_size: INNER, rotary_pct: 0.5, hidden_act: 'gelu' },
    gpt_neo: { model_type: type, hidden_size: DIM, num_layers: 2, num_heads: 2, intermediate_size: null, vocab_size: 24, max_position_embeddings: 32 },
    opt: { ...shared, ffn_dim: INNER, activation_function: 'relu' },
    llama: { ...shared, num_key_value_heads: 1, intermediate_size: INNER, hidden_act: 'silu', rope_theta: 10000 },
  }[type];
}

export function shapes(type: Family): Record<string, number[]> {
  const inner = type === 'gpt_neo' ? DIM * 4 : INNER;
  const out: Record<string, number[]> = {};
  const linear = (name: string, outputs: number, inputs: number, bias = true) => {
    out[`${name}.weight`] = [outputs, inputs];
    if (bias) out[`${name}.bias`] = [outputs];
  };
  const norm = (name: string, bias = true) => {
    out[`${name}.weight`] = [DIM];
    if (bias) out[`${name}.bias`] = [DIM];
  };
  if (type === 'gpt2' || type === 'gpt_neo') {
    const p = type === 'gpt_neo' ? 'transformer.' : '';
    out[`${p}wte.weight`] = [24, DIM];
    out[`${p}wpe.weight`] = [32, DIM];
    norm(`${p}ln_f`);
    for (let i = 0; i < 2; i++) {
      norm(`${p}h.${i}.ln_1`);
      norm(`${p}h.${i}.ln_2`);
      if (type === 'gpt2') {
        // Conv1D stores inputs first.
        for (const [name, inputs, outputs] of [['attn.c_attn', DIM, DIM * 3], ['attn.c_proj', DIM, DIM], ['mlp.c_fc', DIM, inner], ['mlp.c_proj', inner, DIM]] as const) {
          out[`h.${i}.${name}.weight`] = [inputs, outputs];
          out[`h.${i}.${name}.bias`] = [outputs];
        }
        out[`h.${i}.attn.bias`] = [1, 1, 32, 32];
      } else {
        for (const part of ['q_proj', 'k_proj', 'v_proj']) linear(`${p}h.${i}.attn.attention.${part}`, DIM, DIM, false);
        linear(`${p}h.${i}.attn.attention.out_proj`, DIM, DIM);
        linear(`${p}h.${i}.mlp.c_fc`, inner, DIM);
        linear(`${p}h.${i}.mlp.c_proj`, DIM, inner);
      }
    }
  } else if (type === 'gpt_neox') {
    out['gpt_neox.embed_in.weight'] = [24, DIM];
    out['embed_out.weight'] = [24, DIM];
    norm('gpt_neox.final_layer_norm');
    for (let i = 0; i < 2; i++) {
      const b = `gpt_neox.layers.${i}.`;
      norm(`${b}input_layernorm`);
      norm(`${b}post_attention_layernorm`);
      linear(`${b}attention.query_key_value`, DIM * 3, DIM);
      linear(`${b}attention.dense`, DIM, DIM);
      linear(`${b}mlp.dense_h_to_4h`, inner, DIM);
      linear(`${b}mlp.dense_4h_to_h`, DIM, inner);
    }
  } else if (type === 'opt') {
    out['model.decoder.embed_tokens.weight'] = [24, DIM];
    out['model.decoder.embed_positions.weight'] = [34, DIM];
    norm('model.decoder.final_layer_norm');
    for (let i = 0; i < 2; i++) {
      const b = `model.decoder.layers.${i}.`;
      norm(`${b}self_attn_layer_norm`);
      norm(`${b}final_layer_norm`);
      for (const part of ['q_proj', 'k_proj', 'v_proj', 'out_proj']) linear(`${b}self_attn.${part}`, DIM, DIM);
      linear(`${b}fc1`, inner, DIM);
      linear(`${b}fc2`, DIM, inner);
    }
  } else {
    out['model.embed_tokens.weight'] = [24, DIM];
    norm('model.norm', false);
    for (let i = 0; i < 2; i++) {
      const b = `model.layers.${i}.`;
      norm(`${b}input_layernorm`, false);
      norm(`${b}post_attention_layernorm`, false);
      linear(`${b}self_attn.q_proj`, DIM, DIM, false);
      linear(`${b}self_attn.k_proj`, DIM / 2, DIM, false);
      linear(`${b}self_attn.v_proj`, DIM / 2, DIM, false);
      linear(`${b}self_attn.o_proj`, DIM, DIM, false);
      linear(`${b}mlp.gate_proj`, inner, DIM, false);
      linear(`${b}mlp.up_proj`, inner, DIM, false);
      linear(`${b}mlp.down_proj`, DIM, inner, false);
    }
  }
  return out;
}

export const sizeOf = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

export function fill(name: string, shape: number[]): Float32Array {
  const seed = [...name].reduce((sum, char) => sum + char.charCodeAt(0), 0);
  // Quarter steps of 1/64 survive float16 and bfloat16 exactly, so formats can be compared bit for bit.
  return Float32Array.from({ length: sizeOf(shape) }, (_, i) => Math.round(Math.sin(i * 12.9898 + seed) * 24) / 64 + (shape.length === 1 && name.endsWith('weight') ? 1 : 0));
}

export type Dtype = 'F32' | 'F16' | 'BF16';

function pack(values: Float32Array, dtype: Dtype): Uint8Array {
  if (dtype === 'F32') return new Uint8Array(values.buffer);
  const bits = new Uint32Array(values.buffer);
  if (dtype === 'BF16') return new Uint8Array(Uint16Array.from(bits, (b) => b >>> 16).buffer);
  return new Uint8Array(Uint16Array.from(bits, (b) => {
    if (!(b & 0x7fffffff)) return b >>> 16;
    return ((b >>> 16) & 0x8000) | ((((b >>> 23) & 255) - 112) << 10) | ((b >>> 13) & 1023);
  }).buffer);
}

export function safetensors(name: string, tensors: Record<string, number[]>, dtype: Dtype = 'F32'): File {
  const parts = Object.entries(tensors).map(([key, shape]) => pack(fill(key, shape), dtype));
  let at = 0;
  const header = Object.fromEntries(Object.entries(tensors).map(([key, shape], i) => {
    const start = at;
    at += parts[i].length;
    return [key, { dtype, shape, data_offsets: [start, at] }];
  }));
  const text = new TextEncoder().encode(JSON.stringify(header));
  const length = new Uint8Array(new BigUint64Array([BigInt(text.length)]).buffer);
  return new File([length, text, ...parts] as BlobPart[], name);
}
