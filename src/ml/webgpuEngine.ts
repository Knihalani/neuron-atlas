import type { ModelSpec } from '../types';
import type { RuntimeWeights, LayerWeights } from './model';
import type { ForwardCapture } from './cpuEngine';

const TILE = 16;

const MATMUL_WGSL = `
struct Params {
  m: u32,
  n: u32,
  k: u32,
  hasBias: u32,
}
@group(0) @binding(0) var<storage, read> inputA: array<f32>;
@group(0) @binding(1) var<storage, read> weightB: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputC: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> tileA: array<f32, ${TILE * TILE}>;
var<workgroup> tileB: array<f32, ${TILE * TILE}>;

@compute @workgroup_size(${TILE}, ${TILE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  let lx = lid.x;
  let ly = lid.y;
  var acc = 0.0;
  let tiles = (params.k + ${TILE - 1}u) / ${TILE}u;
  for (var tile = 0u; tile < tiles; tile = tile + 1u) {
    let aCol = tile * ${TILE}u + lx;
    if (row < params.m && aCol < params.k) {
      tileA[ly * ${TILE}u + lx] = inputA[row * params.k + aCol];
    } else {
      tileA[ly * ${TILE}u + lx] = 0.0;
    }
    let bRow = tile * ${TILE}u + ly;
    if (bRow < params.k && col < params.n) {
      tileB[ly * ${TILE}u + lx] = weightB[bRow * params.n + col];
    } else {
      tileB[ly * ${TILE}u + lx] = 0.0;
    }
    workgroupBarrier();
    for (var inner = 0u; inner < ${TILE}u; inner = inner + 1u) {
      acc = acc + tileA[ly * ${TILE}u + inner] * tileB[inner * ${TILE}u + lx];
    }
    workgroupBarrier();
  }
  if (row < params.m && col < params.n) {
    var biasValue = 0.0;
    if (params.hasBias != 0u) {
      biasValue = bias[col];
    }
    outputC[row * params.n + col] = acc + biasValue;
  }
}
`;

const LAYERNORM_WGSL = `
struct Params {
  dim: u32,
  hasBias: u32,
  epsBits: u32,
  pad0: u32,
}
@group(0) @binding(0) var<storage, read> inputX: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputY: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> sums: array<f32, 128>;
var<workgroup> squares: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let lane = lid.x;
  let base = row * params.dim;
  var sum = 0.0;
  var sq = 0.0;
  for (var i = lane; i < params.dim; i = i + 128u) {
    let value = inputX[base + i];
    sum = sum + value;
    sq = sq + value * value;
  }
  sums[lane] = sum;
  squares[lane] = sq;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      sums[lane] = sums[lane] + sums[lane + stride];
      squares[lane] = squares[lane] + squares[lane + stride];
    }
    workgroupBarrier();
  }
  let mean = sums[0] / f32(params.dim);
  let variance = squares[0] / f32(params.dim) - mean * mean;
  let inv = inverseSqrt(max(variance, 0.0) + bitcast<f32>(params.epsBits));
  for (var i = lane; i < params.dim; i = i + 128u) {
    var offset = 0.0;
    if (params.hasBias != 0u) {
      offset = beta[i];
    }
    outputY[base + i] = (inputX[base + i] - mean) * inv * gamma[i] + offset;
  }
}
`;

const REPACK_WGSL = `
struct Params {
  seq: u32,
  dim: u32,
  headDim: u32,
  heads: u32,
  mode: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> k: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = params.heads * params.seq * params.headDim;
  let index = gid.x;
  if (index >= total) { return; }
  let perHead = params.seq * params.headDim;
  let head = index / perHead;
  let rem = index - head * perHead;
  let row = rem / params.headDim;
  let d = rem - row * params.headDim;
  var qIndex = 0u;
  var kIndex = 0u;
  var vIndex = 0u;
  if (params.mode == 0u) {
    let base = row * params.dim * 3u + head * params.headDim + d;
    qIndex = base;
    kIndex = base + params.dim;
    vIndex = base + params.dim * 2u;
  } else {
    let base = row * params.dim * 3u + head * params.headDim * 3u + d;
    qIndex = base;
    kIndex = base + params.headDim;
    vIndex = base + params.headDim * 2u;
  }
  q[index] = qkv[qIndex];
  k[index] = qkv[kIndex];
  v[index] = qkv[vIndex];
}
`;

const ROTARY_WGSL = `
struct Params {
  seq: u32,
  headDim: u32,
  rotaryHalf: u32,
  heads: u32,
}
@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read_write> k: array<f32>;
@group(0) @binding(2) var<storage, read> cosine: array<f32>;
@group(0) @binding(3) var<storage, read> sine: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = params.heads * params.seq * params.rotaryHalf;
  let index = gid.x;
  if (index >= total) { return; }
  let perHead = params.seq * params.rotaryHalf;
  let head = index / perHead;
  let rem = index - head * perHead;
  let row = rem / params.rotaryHalf;
  let i = rem - row * params.rotaryHalf;
  let base = (head * params.seq + row) * params.headDim;
  let table = row * params.rotaryHalf + i;
  let c = cosine[table];
  let s = sine[table];
  let qi = base + i;
  let qj = qi + params.rotaryHalf;
  let q1 = q[qi];
  let q2 = q[qj];
  q[qi] = q1 * c - q2 * s;
  q[qj] = q2 * c + q1 * s;
  let ki = base + i;
  let kj = ki + params.rotaryHalf;
  let k1 = k[ki];
  let k2 = k[kj];
  k[ki] = k1 * c - k2 * s;
  k[kj] = k2 * c + k1 * s;
}
`;

const ATTENTION_WGSL = `
struct Params {
  seq: u32,
  dim: u32,
  headDim: u32,
  heads: u32,
}
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputY: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let total = params.heads * params.seq;
  if (index >= total) { return; }
  let head = index / params.seq;
  let row = index - head * params.seq;
  let qBase = (head * params.seq + row) * params.headDim;
  var scores: array<f32, 64>;
  var maximum = -3.402823466e38;
  let scale = inverseSqrt(f32(params.headDim));
  for (var key = 0u; key < 64u; key = key + 1u) {
    if (key > row) { break; }
    let kBase = (head * params.seq + key) * params.headDim;
    var dot = 0.0;
    for (var d = 0u; d < params.headDim; d = d + 1u) {
      dot = dot + q[qBase + d] * k[kBase + d];
    }
    scores[key] = dot * scale;
    maximum = max(maximum, scores[key]);
  }
  var totalScore = 0.0;
  for (var key = 0u; key < 64u; key = key + 1u) {
    if (key > row) { break; }
    scores[key] = exp(scores[key] - maximum);
    totalScore = totalScore + scores[key];
  }
  let invTotal = 1.0 / totalScore;
  for (var d = 0u; d < params.headDim; d = d + 1u) {
    var acc = 0.0;
    for (var key = 0u; key < 64u; key = key + 1u) {
      if (key > row) { break; }
      acc = acc + scores[key] * invTotal * v[(head * params.seq + key) * params.headDim + d];
    }
    outputY[row * params.dim + head * params.headDim + d] = acc;
  }
}
`;

const GELU_WGSL = `
struct Params { count: u32, captureRow: u32, captureOffset: u32, intermediate: u32, mode: u32 }
@group(0) @binding(0) var<storage, read> inputX: array<f32>;
@group(0) @binding(1) var<storage, read_write> outputY: array<f32>;
@group(0) @binding(2) var<storage, read_write> capture: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.count) { return; }
  let x = inputX[index];
  let inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  var activated = 0.0;
  if (params.mode == 1u) {
    let scaled = x / 1.4142135623730951;
    var signValue = 1.0;
    if (scaled < 0.0) { signValue = -1.0; }
    let ax = abs(scaled);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let polynomial = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let erf = signValue * (1.0 - polynomial * exp(-ax * ax));
    activated = 0.5 * x * (1.0 + erf);
  } else {
    // Some drivers compute tanh from exp() and return NaN for large inputs; it is 1 well before 20.
    activated = 0.5 * x * (1.0 + tanh(clamp(inner, -20.0, 20.0)));
  }
  outputY[index] = activated;
  let row = index / params.intermediate;
  if (row == params.captureRow) {
    capture[params.captureOffset + index - row * params.intermediate] = activated;
  }
}
`;

const ADD_WGSL = `
struct Params { count: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read_write> inputX: array<f32>;
@group(0) @binding(1) var<storage, read> addend: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.count) { return; }
  inputX[index] = inputX[index] + addend[index];
}
`;

function align(value: number, multiple: number): number {
  return Math.ceil(value / multiple) * multiple;
}

function makeUniform(device: GPUDevice, values: ArrayBuffer): GPUBuffer {
  const buffer = device.createBuffer({ size: Math.max(16, align(values.byteLength, 16)), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, values);
  return buffer;
}

function u32Uniform(device: GPUDevice, values: number[]): GPUBuffer {
  return makeUniform(device, new Uint32Array(values).buffer);
}

function storageBuffer(device: GPUDevice, data: Float32Array | number, extraUsage = 0): GPUBuffer {
  const size = typeof data === 'number' ? Math.max(4, data * 4) : Math.max(4, data.byteLength);
  const buffer = device.createBuffer({ size: align(size, 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extraUsage });
  if (typeof data !== 'number') device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
  return buffer;
}

interface PipelineSet {
  matmul: GPUComputePipeline;
  layerNorm: GPUComputePipeline;
  repack: GPUComputePipeline;
  rotary: GPUComputePipeline;
  attention: GPUComputePipeline;
  gelu: GPUComputePipeline;
  add: GPUComputePipeline;
}

interface LayerGpuWeights {
  ln1Weight: GPUBuffer;
  ln1Bias: GPUBuffer;
  ln2Weight: GPUBuffer;
  ln2Bias: GPUBuffer;
  qkvWeight: GPUBuffer;
  qkvBias: GPUBuffer;
  attnOutWeight: GPUBuffer;
  attnOutBias: GPUBuffer;
  fcWeight: GPUBuffer;
  fcBias: GPUBuffer;
  downWeight: GPUBuffer;
  downBias: GPUBuffer;
}

export class WebGpuTransformerEngine {
  readonly backend = 'webgpu' as const;
  readonly maxSequence = 64;

  private constructor(
    private device: GPUDevice,
    private spec: ModelSpec,
    private weights: RuntimeWeights,
    private pipelines: PipelineSet,
    private layerWeights: LayerGpuWeights[],
    private scratch: Record<string, GPUBuffer>,
    private uniforms: Record<string, GPUBuffer>,
    private activationReadback: GPUBuffer,
  ) {}

  static async create(spec: ModelSpec, weights: RuntimeWeights): Promise<WebGpuTransformerEngine> {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter is available');
    const device = await adapter.requestDevice();
    device.addEventListener?.('uncapturederror', (event) => {
      console.error('WebGPU error', (event as GPUUncapturedErrorEvent).error.message);
    });

    const moduleCache = new Map<string, GPUShaderModule>();
    const moduleFor = (code: string) => {
      let module = moduleCache.get(code);
      if (!module) {
        module = device.createShaderModule({ code });
        moduleCache.set(code, module);
      }
      return module;
    };
    const pipeline = async (label: string, code: string) => {
      const module = moduleFor(code);
      const compilation = await module.getCompilationInfo();
      const errors = compilation.messages.filter((message) => message.type === 'error');
      if (errors.length) {
        throw new Error(`${label} shader failed validation: ${errors.map((message) => `${message.lineNum}:${message.linePos} ${message.message}`).join('; ')}`);
      }
      return device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
    };
    const [matmul, layerNorm, repack, rotary, attention, gelu, add] = await Promise.all([
      pipeline('matmul', MATMUL_WGSL),
      pipeline('layerNorm', LAYERNORM_WGSL),
      pipeline('repack', REPACK_WGSL),
      pipeline('rotary', ROTARY_WGSL),
      pipeline('attention', ATTENTION_WGSL),
      pipeline('gelu', GELU_WGSL),
      pipeline('add', ADD_WGSL),
    ]);
    const pipelines: PipelineSet = { matmul, layerNorm, repack, rotary, attention, gelu, add };

    const zeroHidden = new Float32Array(spec.hiddenSize);
    const zeroInter = new Float32Array(spec.intermediateSize);
    const layerWeights = weights.layers.map((layer: LayerWeights) => ({
      ln1Weight: storageBuffer(device, layer.ln1Weight),
      ln1Bias: storageBuffer(device, layer.ln1Bias ?? zeroHidden),
      ln2Weight: storageBuffer(device, layer.ln2Weight),
      ln2Bias: storageBuffer(device, layer.ln2Bias ?? zeroHidden),
      qkvWeight: storageBuffer(device, layer.qkvWeight),
      qkvBias: storageBuffer(device, layer.qkvBias ?? new Float32Array(spec.hiddenSize * 3)),
      attnOutWeight: storageBuffer(device, layer.attnOutWeight),
      attnOutBias: storageBuffer(device, layer.attnOutBias ?? zeroHidden),
      fcWeight: storageBuffer(device, layer.fcWeight),
      fcBias: storageBuffer(device, layer.fcBias ?? zeroInter),
      downWeight: storageBuffer(device, layer.downWeight),
      downBias: storageBuffer(device, layer.downBias ?? zeroHidden),
    }));

    const seq = 64;
    const dim = spec.hiddenSize;
    const inter = spec.intermediateSize;
    const scratch: Record<string, GPUBuffer> = {
      x: storageBuffer(device, seq * dim),
      norm: storageBuffer(device, seq * dim),
      qkv: storageBuffer(device, seq * dim * 3),
      q: storageBuffer(device, seq * dim),
      k: storageBuffer(device, seq * dim),
      v: storageBuffer(device, seq * dim),
      attention: storageBuffer(device, seq * dim),
      proj: storageBuffer(device, seq * dim),
      fc: storageBuffer(device, seq * inter),
      act: storageBuffer(device, seq * inter),
      mlp: storageBuffer(device, seq * dim),
      capture: storageBuffer(device, spec.layerCount * inter),
    };

    const epsBits = new Uint32Array(new Float32Array([spec.layerNormEps]).buffer)[0];
    const uniforms: Record<string, GPUBuffer> = {
      ln: u32Uniform(device, [dim, 1, epsBits, 0]),
      lnNoBias: u32Uniform(device, [dim, 0, epsBits, 0]),
      qkvMatmul: u32Uniform(device, [seq, dim * 3, dim, 1]),
      squareMatmul: u32Uniform(device, [seq, dim, dim, 1]),
      fcMatmul: u32Uniform(device, [seq, inter, dim, 1]),
      downMatmul: u32Uniform(device, [seq, dim, inter, 1]),
      repack: u32Uniform(device, [seq, dim, spec.headDim, spec.headCount, spec.architecture === 'gpt2' ? 0 : 1, 0, 0, 0]),
      rotary: u32Uniform(device, [seq, spec.headDim, Math.max(1, (spec.rotaryDim ?? 0) / 2), spec.headCount]),
      attention: u32Uniform(device, [seq, dim, spec.headDim, spec.headCount]),
      gelu: u32Uniform(device, [seq * inter, 0, 0, 0]),
      addHidden: u32Uniform(device, [seq * dim, 0, 0, 0]),
    };

    if (spec.rotaryDim) {
      const half = spec.rotaryDim / 2;
      const cos = new Float32Array(seq * half);
      const sin = new Float32Array(seq * half);
      for (let row = 0; row < seq; row++) {
        for (let i = 0; i < half; i++) {
          const angle = row / Math.pow(10000, (2 * i) / (half * 2));
          cos[row * half + i] = Math.cos(angle);
          sin[row * half + i] = Math.sin(angle);
        }
      }
      scratch.rotaryCos = storageBuffer(device, cos);
      scratch.rotarySin = storageBuffer(device, sin);
    } else {
      scratch.rotaryCos = storageBuffer(device, new Float32Array(1));
      scratch.rotarySin = storageBuffer(device, new Float32Array(1));
    }

    const activationReadback = device.createBuffer({
      size: align(spec.layerCount * inter * 4, 4),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    return new WebGpuTransformerEngine(device, spec, weights, pipelines, layerWeights, scratch, uniforms, activationReadback);
  }

  private bindMatmul(input: GPUBuffer, weight: GPUBuffer, output: GPUBuffer, bias: GPUBuffer, uniform: GPUBuffer): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.pipelines.matmul.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input } },
        { binding: 1, resource: { buffer: weight } },
        { binding: 2, resource: { buffer: output } },
        { binding: 3, resource: { buffer: bias } },
        { binding: 4, resource: { buffer: uniform } },
      ],
    });
  }

  private bindLayerNorm(input: GPUBuffer, weight: GPUBuffer, bias: GPUBuffer, output: GPUBuffer, uniform: GPUBuffer): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.pipelines.layerNorm.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input } },
        { binding: 1, resource: { buffer: weight } },
        { binding: 2, resource: { buffer: bias } },
        { binding: 3, resource: { buffer: output } },
        { binding: 4, resource: { buffer: uniform } },
      ],
    });
  }

  private bindSimple(pipeline: GPUComputePipeline, buffers: GPUBuffer[], uniform?: GPUBuffer): GPUBindGroup {
    const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
    if (uniform) entries.push({ binding: buffers.length, resource: { buffer: uniform } });
    return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  }

  private writeEmbeddings(inputIds: number[]): void {
    const seq = this.maxSequence;
    const dim = this.spec.hiddenSize;
    const x = new Float32Array(seq * dim);
    const pad = inputIds[0] ?? 0;
    for (let row = 0; row < seq; row++) {
      const token = inputIds[row] ?? pad;
      const embBase = token * dim;
      const posBase = row * dim;
      for (let d = 0; d < dim; d++) {
        x[row * dim + d] = this.weights.embeddings[embBase + d] + (this.weights.positions ? this.weights.positions[posBase + d] : 0);
      }
    }
    this.device.queue.writeBuffer(this.scratch.x, 0, x);
  }

  async forward(inputIdsInput: number[], captureTokens = false): Promise<ForwardCapture> {
    const inputIds = inputIdsInput.slice(0, this.maxSequence);
    const originalLength = inputIds.length;
    this.writeEmbeddings(inputIds);
    const encoder = this.device.createCommandEncoder();
    let pass = encoder.beginComputePass();
    const seq = this.maxSequence;
    const dim = this.spec.hiddenSize;
    const inter = this.spec.intermediateSize;
    const rowBytes = originalLength * inter * 4;
    const tokenReadback = captureTokens
      ? this.device.createBuffer({ size: rowBytes * this.spec.layerCount, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      : undefined;

    const matmul = (input: GPUBuffer, weight: GPUBuffer, output: GPUBuffer, bias: GPUBuffer, uniform: GPUBuffer, outDim: number) => {
      pass.setPipeline(this.pipelines.matmul);
      pass.setBindGroup(0, this.bindMatmul(input, weight, output, bias, uniform));
      pass.dispatchWorkgroups(Math.ceil(outDim / TILE), Math.ceil(seq / TILE), 1);
    };
    const layerNorm = (weight: GPUBuffer, bias: GPUBuffer, hasBias: boolean) => {
      pass.setPipeline(this.pipelines.layerNorm);
      pass.setBindGroup(0, this.bindLayerNorm(this.scratch.x, weight, bias, this.scratch.norm, hasBias ? this.uniforms.ln : this.uniforms.lnNoBias));
      pass.dispatchWorkgroups(seq, 1, 1);
    };
    const repack = () => {
      pass.setPipeline(this.pipelines.repack);
      pass.setBindGroup(0, this.bindSimple(this.pipelines.repack, [this.scratch.qkv, this.scratch.q, this.scratch.k, this.scratch.v], this.uniforms.repack));
      pass.dispatchWorkgroups(Math.ceil((seq * dim) / 64), 1, 1);
    };
    const rotary = () => {
      if (!this.spec.rotaryDim) return;
      pass.setPipeline(this.pipelines.rotary);
      pass.setBindGroup(0, this.bindSimple(this.pipelines.rotary, [this.scratch.q, this.scratch.k, this.scratch.rotaryCos, this.scratch.rotarySin], this.uniforms.rotary));
      pass.dispatchWorkgroups(Math.ceil((this.spec.headCount * seq * (this.spec.rotaryDim / 2)) / 64), 1, 1);
    };
    const attend = () => {
      pass.setPipeline(this.pipelines.attention);
      pass.setBindGroup(0, this.bindSimple(this.pipelines.attention, [this.scratch.q, this.scratch.k, this.scratch.v, this.scratch.attention], this.uniforms.attention));
      pass.dispatchWorkgroups(Math.ceil((this.spec.headCount * seq) / 64), 1, 1);
    };
    const gelu = (layerIndex: number) => {
      const geluUniform = u32Uniform(this.device, [seq * inter, originalLength - 1, layerIndex * inter, inter, this.spec.activation === 'gelu' ? 1 : 0]);
      pass.setPipeline(this.pipelines.gelu);
      pass.setBindGroup(0, this.bindSimple(this.pipelines.gelu, [this.scratch.fc, this.scratch.act, this.scratch.capture], geluUniform));
      pass.dispatchWorkgroups(Math.ceil((seq * inter) / 64), 1, 1);
    };
    const add = (addend: GPUBuffer) => {
      pass.setPipeline(this.pipelines.add);
      pass.setBindGroup(0, this.bindSimple(this.pipelines.add, [this.scratch.x, addend], this.uniforms.addHidden));
      pass.dispatchWorkgroups(Math.ceil((seq * dim) / 64), 1, 1);
    };

    for (let layerIndex = 0; layerIndex < this.spec.layerCount; layerIndex++) {
      const layer = this.layerWeights[layerIndex];
      const attention = () => {
        matmul(this.scratch.norm, layer.qkvWeight, this.scratch.qkv, layer.qkvBias, this.uniforms.qkvMatmul, dim * 3);
        repack();
        rotary();
        attend();
        matmul(this.scratch.attention, layer.attnOutWeight, this.scratch.proj, layer.attnOutBias, this.uniforms.squareMatmul, dim);
      };
      const mlp = () => {
        matmul(this.scratch.norm, layer.fcWeight, this.scratch.fc, layer.fcBias, this.uniforms.fcMatmul, inter);
        gelu(layerIndex);
        if (tokenReadback) {
          // Copies cannot happen inside a pass, and the next layer overwrites this buffer.
          pass.end();
          encoder.copyBufferToBuffer(this.scratch.act, 0, tokenReadback, layerIndex * rowBytes, rowBytes);
          pass = encoder.beginComputePass();
        }
        matmul(this.scratch.act, layer.downWeight, this.scratch.mlp, layer.downBias, this.uniforms.downMatmul, dim);
      };

      if (this.spec.parallelResidual) {
        layerNorm(layer.ln1Weight, layer.ln1Bias, !!this.weights.layers[layerIndex].ln1Bias);
        attention();
        layerNorm(layer.ln2Weight, layer.ln2Bias, !!this.weights.layers[layerIndex].ln2Bias);
        mlp();
        add(this.scratch.proj);
        add(this.scratch.mlp);
      } else {
        layerNorm(layer.ln1Weight, layer.ln1Bias, !!this.weights.layers[layerIndex].ln1Bias);
        attention();
        add(this.scratch.proj);
        layerNorm(layer.ln2Weight, layer.ln2Bias, !!this.weights.layers[layerIndex].ln2Bias);
        mlp();
        add(this.scratch.mlp);
      }
    }
    pass.end();
    encoder.copyBufferToBuffer(this.scratch.capture, 0, this.activationReadback, 0, this.spec.layerCount * inter * 4);
    this.device.queue.submit([encoder.finish()]);
    await this.activationReadback.mapAsync(GPUMapMode.READ);
    const copy = this.activationReadback.getMappedRange().slice(0);
    this.activationReadback.unmap();
    let tokenActivations: Float32Array | undefined;
    if (tokenReadback) {
      await tokenReadback.mapAsync(GPUMapMode.READ);
      const byLayer = new Float32Array(tokenReadback.getMappedRange());
      tokenActivations = new Float32Array(byLayer.length);
      for (let layer = 0; layer < this.spec.layerCount; layer++) {
        for (let row = 0; row < originalLength; row++) {
          const start = (layer * originalLength + row) * inter;
          tokenActivations.set(byLayer.subarray(start, start + inter), (row * this.spec.layerCount + layer) * inter);
        }
      }
      tokenReadback.destroy();
    }
    return {
      activations: new Float32Array(copy),
      tokenActivations,
      finalHidden: new Float32Array(dim),
      sequenceLength: originalLength,
    };
  }
}
