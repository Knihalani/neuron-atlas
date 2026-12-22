import type { ModelSpec } from '../types';
import { ACTIVATION_MODE, rotaryTables } from './cpuEngine';
import { MAX_TOKENS, type Batch, type Captured, type Engine, type Silence } from './engine';
import type { Matrix, Norm, Weights } from './model';

/**
 * out = a × w + bias, computed as 4 × 4 blocks so every load is a whole vec4.
 * Weights stay in the format they were published in and are widened on load.
 */
const matmul = (dtype: Matrix['dtype'], order: Matrix['order']) => {
  const load = {
    F32: 'return w[i];',
    F16: 'let p = w[i]; return vec4f(unpack2x16float(p.x), unpack2x16float(p.y));',
    BF16: 'let p = w[i]; return bitcast<vec4f>(vec4u(p.x << 16u, p.x & 0xffff0000u, p.y << 16u, p.y & 0xffff0000u));',
  }[dtype];
  const [index, product] = order === 'output-rows'
    ? ['(col * 4u + j) * inputs + k', (a: string) => `${a} * m`]
    : ['(k * 4u + j) * outputs + col', (a: string) => `m * ${a}`];
  return /* wgsl */`
@group(0) @binding(0) var<storage, read> a: array<vec4f>;
@group(0) @binding(1) var<storage, read> w: array<${dtype === 'F32' ? 'vec4f' : 'vec2u'}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4f>;
@group(0) @binding(4) var<uniform> size: vec4u;
fn weight(i: u32) -> vec4f { ${load} }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let col = id.x; let row = id.y * 4u;
  let inputs = size.x; let outputs = size.y;
  if (col >= outputs || row >= size.z) { return; }
  var o0 = vec4f(); var o1 = vec4f(); var o2 = vec4f(); var o3 = vec4f();
  for (var k = 0u; k < inputs; k++) {
    var m: mat4x4f;
    for (var j = 0u; j < 4u; j++) { m[j] = weight(${index}); }
    o0 += ${product('a[row * inputs + k]')};
    o1 += ${product('a[(row + 1u) * inputs + k]')};
    o2 += ${product('a[(row + 2u) * inputs + k]')};
    o3 += ${product('a[(row + 3u) * inputs + k]')};
  }
  let b = bias[col];
  out[row * outputs + col] = o0 + b;
  out[(row + 1u) * outputs + col] = o1 + b;
  out[(row + 2u) * outputs + col] = o2 + b;
  out[(row + 3u) * outputs + col] = o3 + b;
}`;
};

const NORM = /* wgsl */`
struct Size { width: u32, rows: u32, rms: u32, eps: f32 }
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> weight: array<vec4f>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4f>;
@group(0) @binding(4) var<uniform> size: Size;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= size.rows) { return; }
  let base = id.x * size.width;
  let n = f32(size.width * 4u);
  var mean = 0.0;
  if (size.rms == 0u) {
    var sum = vec4f();
    for (var i = 0u; i < size.width; i++) { sum += x[base + i]; }
    mean = dot(sum, vec4f(1.0)) / n;
  }
  var square = vec4f();
  for (var i = 0u; i < size.width; i++) { let d = x[base + i] - mean; square += d * d; }
  let scale = inverseSqrt(dot(square, vec4f(1.0)) / n + size.eps);
  for (var i = 0u; i < size.width; i++) { out[base + i] = (x[base + i] - mean) * scale * weight[i] + bias[i]; }
}`;

const HEADS = /* wgsl */`
struct Size { rows: u32, width: u32, heads: u32, kvHeads: u32, headDim: u32, half: u32, qStride: u32, kBase: u32, vBase: u32, kvStride: u32, scale: f32, pad: u32 }`;

const ROTARY = /* wgsl */`${HEADS}
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> start: array<u32>;
@group(0) @binding(2) var<storage, read> table: array<vec2f>;
@group(0) @binding(3) var<uniform> size: Size;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let each = size.heads + size.kvHeads;
  let row = id.x / each;
  if (row >= size.rows) { return; }
  let slot = id.x % each;
  var base = row * size.width + slot * size.qStride;
  if (slot >= size.heads) { base = row * size.width + size.kBase + (slot - size.heads) * size.kvStride; }
  let at = (row - start[row]) * size.half;
  for (var i = 0u; i < size.half; i++) {
    let t = table[at + i];
    let a = x[base + i]; let b = x[base + i + size.half];
    x[base + i] = a * t.x - b * t.y;
    x[base + i + size.half] = b * t.x + a * t.y;
  }
}`;

const ATTENTION = /* wgsl */`${HEADS}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> start: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> size: Size;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x / size.heads;
  if (row >= size.rows) { return; }
  let head = id.x % size.heads;
  let group = (head * size.kvHeads / size.heads) * size.kvStride;
  let q = row * size.width + head * size.qStride;
  let first = start[row];
  let n = min(row - first + 1u, ${MAX_TOKENS}u);
  var scores: array<f32, ${MAX_TOKENS}>;
  var high = -3e38;
  for (var j = 0u; j < n; j++) {
    let k = (first + j) * size.width + size.kBase + group;
    var s = 0.0;
    for (var d = 0u; d < size.headDim; d++) { s += x[q + d] * x[k + d]; }
    scores[j] = s * size.scale;
    high = max(high, scores[j]);
  }
  var total = 0.0;
  for (var j = 0u; j < n; j++) { scores[j] = exp(scores[j] - high); total += scores[j]; }
  let to = (row * size.heads + head) * size.headDim;
  for (var d = 0u; d < size.headDim; d++) {
    var s = 0.0;
    for (var j = 0u; j < n; j++) { s += scores[j] * x[(first + j) * size.width + size.vBase + group + d]; }
    out[to + d] = s / total;
  }
}`;

// exp() of a large input is not finite on every driver, so inputs are clamped where the result has long settled.
const activate = (mode: number, gated: boolean) => /* wgsl */`
@group(0) @binding(0) var<storage, read> x: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4f>;
@group(0) @binding(2) var<uniform> size: vec4u;
fn logistic(v: vec4f) -> vec4f { return 1.0 / (1.0 + exp(clamp(-v, vec4f(-80.0), vec4f(80.0)))); }
fn act(v: vec4f) -> vec4f {
  ${[
    'return v * logistic(1.5957691216057308 * (v + 0.044715 * v * v * v));',
    `let y = clamp(abs(v) * 0.7071067811865476, vec4f(0.0), vec4f(8.0));
  let t = 1.0 / (1.0 + 0.3275911 * y);
  let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return 0.5 * v * (1.0 + sign(v) * (1.0 - p * exp(-y * y)));`,
    'return max(v, vec4f());',
    'return v * logistic(v);',
  ][mode]}
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let width = size.x;
  if (id.x >= width || id.y >= size.y) { return; }
  let source = id.y * width * ${gated ? 2 : 1}u + id.x;
  out[id.y * width + id.x] = act(x[source])${gated ? ' * x[source + width]' : ''};
}`;

const ADD = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> y: array<vec4f>;
@group(0) @binding(2) var<uniform> size: vec4u;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= size.x || id.y >= size.y) { return; }
  let i = id.y * size.x + id.x;
  x[i] += y[i];
}`;

/** Holds masked neurons at a set value. The buffer has every mask, then every value. */
const SILENCE = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(1) var<storage, read> quiet: array<vec4f>;
@group(0) @binding(2) var<uniform> size: vec4u;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= size.x || id.y >= size.y) { return; }
  let i = id.y * size.x + id.x;
  x[i] = mix(x[i], quiet[size.x + id.x], quiet[id.x]);
}`;

interface GpuMatrix { data: GPUBuffer; bias: GPUBuffer; pipeline: GPUComputePipeline; inputs: number; outputs: number }
interface GpuNorm { weight: GPUBuffer; bias: GPUBuffer }
interface GpuLayer { norm1: GpuNorm; norm2: GpuNorm; qkv: GpuMatrix; attentionOut: GpuMatrix; up: GpuMatrix; down: GpuMatrix }

const { ceil } = Math;

export class GpuEngine implements Engine {
  readonly backend = 'webgpu' as const;

  private constructor(
    private device: GPUDevice,
    private spec: ModelSpec,
    private layers: GpuLayer[],
    private pipelines: Record<'norm' | 'rotary' | 'attention' | 'activate' | 'add' | 'silence', GPUComputePipeline>,
    private rotaryTable: GPUBuffer,
  ) {}

  static async create(spec: ModelSpec, weights: Weights, allowEmulated = false): Promise<GpuEngine> {
    if (![spec.hiddenSize, spec.intermediateSize, spec.headCount * spec.headDim, spec.qkv.width].every((size) => size % 4 === 0)) {
      throw new Error('This model’s sizes are not multiples of four');
    }
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    // Browsers without a usable GPU may imitate one on the processor, which is slower than our own CPU path.
    if (!allowEmulated && adapter.info.isFallbackAdapter) throw new Error('The GPU is emulated');
    const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
    const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');

    const compiled = new Map<string, Promise<GPUComputePipeline>>();
    const compile = (code: string) => {
      let pipeline = compiled.get(code);
      if (!pipeline) {
        const module = device.createShaderModule({ code });
        pipeline = module.getCompilationInfo().then(({ messages }) => {
          const errors = messages.filter((message) => message.type === 'error').map((message) => `${message.lineNum}: ${message.message}`);
          if (errors.length) throw new Error(`A shader did not compile (${errors.join('; ')})`);
          return device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
        });
        compiled.set(code, pipeline);
      }
      return pipeline;
    };
    const upload = (data: ArrayBufferView) => {
      const buffer = device.createBuffer({ size: ceil(data.byteLength / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      buffer.unmap();
      return buffer;
    };
    // One buffer of zeros stands in for every bias a model does without.
    const zeros = upload(new Float32Array(Math.max(spec.qkv.width, spec.intermediateSize * 2, spec.hiddenSize)));
    const matrix = async (m: Matrix): Promise<GpuMatrix> => ({
      data: upload(m.bytes), bias: m.bias ? upload(m.bias) : zeros, inputs: m.inputs, outputs: m.outputs, pipeline: await compile(matmul(m.dtype, m.order)),
    });
    const norm = (n: Norm): GpuNorm => ({ weight: upload(n.weight), bias: n.bias ? upload(n.bias) : zeros });

    const [normP, rotary, attention, activateP, add, silence, layers] = await Promise.all([
      compile(NORM), compile(ROTARY), compile(ATTENTION), compile(activate(ACTIVATION_MODE[spec.activation], spec.gated)), compile(ADD), compile(SILENCE),
      Promise.all(weights.layers.map(async (layer) => ({
        norm1: norm(layer.norm1), norm2: norm(layer.norm2),
        qkv: await matrix(layer.qkv), attentionOut: await matrix(layer.attentionOut), up: await matrix(layer.up), down: await matrix(layer.down),
      }))),
    ]);
    let table = new Float32Array(4);
    if (spec.rotary) {
      const { cosine, sine } = rotaryTables(spec.rotary, MAX_TOKENS);
      table = new Float32Array(cosine.length * 2);
      cosine.forEach((value, i) => { table[i * 2] = value; table[i * 2 + 1] = sine[i]; });
    }
    const engine = new GpuEngine(device, spec, layers, { norm: normP, rotary, attention, activate: activateP, add, silence }, upload(table));
    const problem = await device.popErrorScope() ?? await device.popErrorScope();
    if (problem) {
      device.destroy();
      throw new Error(problem.message);
    }
    return engine;
  }

  async run(batch: Batch, capture: number[], { onLayer, silence }: { onLayer?: (layer: number) => void; silence?: Silence } = {}): Promise<Captured> {
    const { device, spec, pipelines } = this;
    const { hiddenSize: dim, intermediateSize: inter, headCount, kvHeadCount, headDim, qkv } = spec;
    const rows = ceil(batch.rows / 4) * 4;
    const upWidth = inter * (spec.gated ? 2 : 1);
    const made: GPUBuffer[] = [];
    const keep = (buffer: GPUBuffer) => { made.push(buffer); return buffer; };
    const { STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ } = GPUBufferUsage;
    const space = (floats: number) => keep(device.createBuffer({ size: floats * 4, usage: STORAGE | COPY_SRC | COPY_DST }));
    const uniform = (values: number[], floats: Record<number, number> = {}) => {
      const data = new ArrayBuffer(ceil(values.length / 4) * 16);
      new Uint32Array(data).set(values);
      for (const [i, value] of Object.entries(floats)) new Float32Array(data)[Number(i)] = value;
      const buffer = keep(device.createBuffer({ size: data.byteLength, usage: UNIFORM | COPY_DST }));
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };

    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    const x = space(rows * dim);
    const normed = space(rows * dim);
    const mixed = space(rows * Math.max(qkv.width, upWidth));
    const inner = space(rows * Math.max(headCount * headDim, inter));
    const attended = space(rows * dim);
    const written = space(rows * dim);
    const start = space(rows);
    device.queue.writeBuffer(x, 0, batch.hidden);
    device.queue.writeBuffer(start, 0, batch.start as Uint32Array<ArrayBuffer>);
    const heads = uniform(
      [rows, qkv.width, headCount, kvHeadCount, headDim, (spec.rotary?.dims ?? 0) / 2, qkv.qStride, qkv.kBase, qkv.vBase, qkv.kvStride, 0, 0],
      { 10: spec.scaleAttention ? 1 / Math.sqrt(headDim) : 1 },
    );
    const normSize = uniform([dim / 4, rows, spec.norm === 'rms' ? 1 : 0, 0], { 3: spec.normEps });
    const actSize = uniform([inter / 4, rows, 0, 0]);
    const addSize = uniform([dim / 4, rows, 0, 0]);

    // Captured rows usually come in runs, so copy each run at once.
    const runs: Array<{ row: number; count: number; to: number }> = [];
    capture.forEach((row, i) => {
      const last = runs[runs.length - 1];
      if (last && last.row + last.count === row) last.count++;
      else runs.push({ row, count: 1, to: i });
    });
    const neurons = spec.layerCount * inter;
    const readback = keep(device.createBuffer({ size: capture.length * (neurons + dim) * 4, usage: COPY_DST | MAP_READ }));

    const groups = new Map<string, GPUBindGroup>();
    const ids = new Map<object, number>();
    const idOf = (item: object) => { if (!ids.has(item)) ids.set(item, ids.size); return ids.get(item)!; };
    let pass: GPUComputePassEncoder;
    const dispatch = (pipeline: GPUComputePipeline, buffers: GPUBuffer[], wide: number, high = 1) => {
      const key = [pipeline, ...buffers].map(idOf).join();
      let group = groups.get(key);
      if (!group) {
        group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
        groups.set(key, group);
      }
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(ceil(wide), ceil(high));
    };
    const sizes = new Map<string, GPUBuffer>();
    const multiply = (input: GPUBuffer, m: GpuMatrix, output: GPUBuffer) => {
      const key = `${m.inputs},${m.outputs}`;
      let size = sizes.get(key);
      if (!size) sizes.set(key, size = uniform([m.inputs / 4, m.outputs / 4, rows, 0]));
      dispatch(m.pipeline, [input, m.data, m.bias, output, size], m.outputs / 32, rows / 32);
    };
    const normalise = (n: GpuNorm) => dispatch(pipelines.norm, [x, n.weight, n.bias, normed, normSize], rows / 16);
    const addTo = (y: GPUBuffer) => dispatch(pipelines.add, [x, y, addSize], dim / 32, rows / 8);

    for (const [index, layer] of this.layers.entries()) {
      const encoder = device.createCommandEncoder();
      pass = encoder.beginComputePass();
      normalise(layer.norm1);
      multiply(normed, layer.qkv, mixed);
      if (spec.rotary) dispatch(pipelines.rotary, [mixed, start, this.rotaryTable, heads], (rows * (headCount + kvHeadCount)) / 64);
      dispatch(pipelines.attention, [mixed, start, inner, heads], (rows * headCount) / 64);
      multiply(inner, layer.attentionOut, attended);
      if (!spec.parallelResidual) addTo(attended);
      normalise(layer.norm2);
      multiply(normed, layer.up, mixed);
      dispatch(pipelines.activate, [mixed, inner, actSize], inter / 32, rows / 8);
      if (silence?.mask.subarray(index * inter, (index + 1) * inter).some(Boolean)) {
        const quiet = new Float32Array(inter * 2);
        quiet.set(silence.mask.subarray(index * inter, (index + 1) * inter));
        quiet.set(silence.value.subarray(index * inter, (index + 1) * inter), inter);
        const held = space(inter * 2);
        device.queue.writeBuffer(held, 0, quiet);
        dispatch(pipelines.silence, [inner, held, actSize], inter / 32, rows / 8);
      }
      multiply(inner, layer.down, written);
      if (spec.parallelResidual) addTo(attended);
      addTo(written);
      pass.end();
      for (const run of runs) {
        encoder.copyBufferToBuffer(inner, run.row * inter * 4, readback, (index * capture.length + run.to) * inter * 4, run.count * inter * 4);
        if (index === spec.layerCount - 1) encoder.copyBufferToBuffer(x, run.row * dim * 4, readback, (capture.length * neurons + run.to * dim) * 4, run.count * dim * 4);
      }
      device.queue.submit([encoder.finish()]);
      if (onLayer) void device.queue.onSubmittedWorkDone().then(() => onLayer(index), () => {});
    }

    await readback.mapAsync(GPUMapMode.READ).catch(() => {});
    const problem = await device.popErrorScope() ?? await device.popErrorScope();
    if (problem || readback.mapState !== 'mapped') {
      for (const buffer of made) buffer.destroy();
      throw new Error(problem?.message ?? 'The GPU stopped responding');
    }
    const all = new Float32Array(readback.getMappedRange());
    const activations = new Float32Array(capture.length * neurons);
    for (let l = 0; l < spec.layerCount; l++) {
      for (let i = 0; i < capture.length; i++) {
        const from = (l * capture.length + i) * inter;
        activations.set(all.subarray(from, from + inter), i * neurons + l * inter);
      }
    }
    const hidden = all.slice(capture.length * neurons);
    for (const buffer of made) buffer.destroy();
    return { activations, hidden };
  }

  destroy() {
    this.device.destroy();
  }
}
