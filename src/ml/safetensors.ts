import type { TensorData } from '../types';

interface SafeTensorHeaderEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export interface LoadedWeights {
  tensors: Map<string, TensorData>;
  parameterCount: number;
  files: string[];
}

function fp16ToFloat32(bits: number): number {
  const sign = (bits & 0x8000) ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 0x1f) return fraction ? NaN : sign * Infinity;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function bf16ToFloat32(bits: number): number {
  const out = new ArrayBuffer(4);
  const u16 = new Uint16Array(out);
  u16[1] = bits;
  return new Float32Array(out)[0];
}

function elementCount(shape: number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

export function decodeTensor(dtype: string, shape: number[], bytes: Uint8Array): TensorData {
  const count = elementCount(shape);
  const copy = bytes.slice().buffer;
  if (dtype === 'F32' || dtype === 'FLOAT32') {
    const data = new Float32Array(copy, 0, count);
    return { shape, data };
  }
  if (dtype === 'F64' || dtype === 'FLOAT64') {
    const src = new Float64Array(copy, 0, count);
    return { shape, data: Float32Array.from(src) };
  }
  if (dtype === 'F16' || dtype === 'FLOAT16' || dtype === 'HALF') {
    const src = new Uint16Array(copy, 0, count);
    const data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = fp16ToFloat32(src[i]);
    return { shape, data };
  }
  if (dtype === 'BF16' || dtype === 'BFLOAT16') {
    const src = new Uint16Array(copy, 0, count);
    const data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = bf16ToFloat32(src[i]);
    return { shape, data };
  }
  if (dtype === 'I32' || dtype === 'INT32') {
    const src = new Int32Array(copy, 0, count);
    return { shape, data: Float32Array.from(src) };
  }
  if (dtype === 'I64' || dtype === 'INT64') {
    const src = new BigInt64Array(copy, 0, count);
    const data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = Number(src[i]);
    return { shape, data };
  }
  if (dtype === 'U8' || dtype === 'UINT8' || dtype === 'BOOL') {
    return { shape, data: Float32Array.from(bytes.slice(0, count)) };
  }
  throw new Error(`Unsupported safetensors dtype ${dtype}`);
}

export async function parseSafetensors(buffer: ArrayBuffer, tensors: Map<string, TensorData>, prefix = ''): Promise<number> {
  if (buffer.byteLength < 8) throw new Error('Safetensors file is too small');
  const view = new DataView(buffer);
  const headerLength = Number(view.getBigUint64(0, true));
  if (headerLength <= 0 || headerLength > buffer.byteLength - 8) {
    throw new Error('Invalid safetensors header length');
  }
  const headerBytes = new Uint8Array(buffer, 8, headerLength);
  const header = JSON.parse(new TextDecoder().decode(headerBytes)) as Record<string, SafeTensorHeaderEntry | string>;
  const dataStart = 8 + headerLength;
  let added = 0;
  for (const [rawName, entry] of Object.entries(header)) {
    if (rawName === '__metadata__' || typeof entry === 'string') continue;
    const [start, end] = entry.data_offsets;
    const bytes = new Uint8Array(buffer, dataStart + start, end - start);
    const name = prefix + rawName;
    if (tensors.has(name)) throw new Error(`Duplicate tensor ${name} across safetensors files`);
    tensors.set(name, decodeTensor(entry.dtype, entry.shape, bytes));
    added++;
  }
  return added;
}

function totalParameters(tensors: Map<string, TensorData>): number {
  let total = 0;
  for (const tensor of tensors.values()) total += tensor.data.length;
  return total;
}

function cleanRelativePath(path: string): string {
  const normalized = path.replace(/\\/g, '/').replace(/^\.?\//, '');
  const parts = normalized.split('/').filter(Boolean);
  return parts.length > 1 ? parts.slice(1).join('/') : normalized;
}

export function isSafetensorsPath(path: string): boolean {
  return path.toLowerCase().endsWith('.safetensors');
}

const CANONICAL_SHARD_PATTERN = /^model(?:\.(?:fp16|bf16|fp32))?(?:-\d{5}-of-\d{5})?(?:\.(?:fp16|bf16|fp32))?\.safetensors$/;

function isCanonicalShardPath(path: string): boolean {
  return CANONICAL_SHARD_PATTERN.test(path.split('/').pop() ?? path);
}

interface CanonicalShard {
  path: string;
  directory: string;
  variant: string;
  index: number;
  total: number;
}

function parseCanonicalShard(path: string): CanonicalShard | null {
  if (!isCanonicalShardPath(path)) return null;
  const filename = path.split('/').pop() ?? path;
  const numbered = filename.match(/-(\d{5})-of-(\d{5})/);
  return {
    path,
    directory: path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '',
    variant: precisionVariant(path),
    index: numbered ? Number(numbered[1]) : 0,
    total: numbered ? Number(numbered[2]) : 0,
  };
}

function chooseIndexlessWeights(paths: string[], description: string): string[] {
  if (paths.includes('model.safetensors')) return ['model.safetensors'];
  if (paths.length === 1) return paths;

  interface Group {
    directory: string;
    variant: string;
    total: number;
    byIndex: Map<number, string>;
    duplicate: boolean;
  }
  const groups = new Map<string, Group>();
  for (const path of paths) {
    const shard = parseCanonicalShard(path);
    if (!shard || shard.directory) continue;
    const key = `${shard.variant}\0${shard.total}`;
    if (!groups.has(key)) {
      groups.set(key, { directory: shard.directory, variant: shard.variant, total: shard.total, byIndex: new Map(), duplicate: false });
    }
    const group = groups.get(key)!;
    group.duplicate ||= group.byIndex.has(shard.index);
    group.byIndex.set(shard.index, shard.path);
  }
  if (!groups.size) {
    throw new Error(`${description} contains multiple safetensors files but no model shard index; refusing to merge unrelated checkpoints`);
  }

  const complete = [...groups.values()].filter((group) => {
    if (group.duplicate) return false;
    if (group.total === 0) return group.byIndex.size === 1;
    return group.byIndex.size === group.total
      && [...group.byIndex.keys()].every((index) => index >= 1 && index <= group.total);
  });
  if (!complete.length) {
    throw new Error(`${description} contains no complete canonical safetensors checkpoint; include its shard index or select one complete checkpoint`);
  }

  const variantPriority = (variant: string) => ['default', 'fp32', 'fp16', 'bf16'].indexOf(variant);
  const rank = (group: Group) => String(variantPriority(group.variant));
  complete.sort((a, b) => rank(a).localeCompare(rank(b)));
  const best = complete[0];
  if (complete.filter((group) => rank(group) === rank(best)).length > 1) {
    throw new Error(`${description} contains multiple complete indexless checkpoint groups; select the intended checkpoint files directly`);
  }
  return [...best.byIndex.keys()].sort((a, b) => a - b).map((index) => best.byIndex.get(index)!);
}

export async function loadUploadedWeights(files: Array<{ path: string; file: File }>): Promise<LoadedWeights> {
  const tensors = new Map<string, TensorData>();
  const byPath = new Map(files.map((f) => [cleanRelativePath(f.path), f.file]));
  const weightFiles = [...byPath.keys()].filter(isSafetensorsPath).sort();
  if (!weightFiles.length) throw new Error('No .safetensors file found in the upload');

  const hasRootModel = weightFiles.includes('model.safetensors');
  const indexPath = hasRootModel
    ? undefined
    : [...byPath.keys()].filter(isShardIndexPath)
      .sort((a, b) => shardIndexPriority(a) - shardIndexPriority(b))[0];
  const ordered: string[] = [];
  if (hasRootModel) {
    ordered.push('model.safetensors');
  } else if (indexPath) {
    const index = JSON.parse(await byPath.get(indexPath)!.text()) as { weight_map?: Record<string, string> };
    const shardSet = [...new Set(Object.values(index.weight_map ?? {}))].sort();
    const indexDir = indexPath.includes('/') ? indexPath.slice(0, indexPath.lastIndexOf('/') + 1) : '';
    for (const shard of shardSet) {
      const shardName = shard.split('/').pop() ?? shard;
      const exactCandidates = [indexDir + shard, shard, indexDir + shardName, shardName];
      const match = exactCandidates.map((candidate) => weightFiles.find((path) => path === candidate)).find(Boolean)
        ?? weightFiles.find((path) => path.endsWith(`/${shard}`))
        ?? weightFiles.find((path) => !path.includes('/') && path.split('/').pop() === shardName)
        ?? weightFiles.find((path) => path.split('/').pop() === shardName);
      if (!match) throw new Error(`Shard ${shard} from ${indexPath} was not found in the upload`);
      ordered.push(match);
    }
  } else {
    ordered.push(...chooseIndexlessWeights(weightFiles, 'The upload'));
  }

  const loadedFiles: string[] = [];
  for (const path of ordered) {
    const file = byPath.get(path)!;
    await parseSafetensors(await file.arrayBuffer(), tensors);
    loadedFiles.push(path);
  }
  return { tensors, parameterCount: totalParameters(tensors), files: loadedFiles };
}

function isShardIndexPath(path: string): boolean {
  return /\.safetensors\.index(?:\.[^/]+)?\.json$/.test(path);
}

function shardIndexPriority(path: string): number {
  return (path.includes('/') ? 2 : 0) + (path.endsWith('.safetensors.index.json') ? 0 : 1);
}

function precisionVariant(path: string): string {
  const filename = path.split('/').pop() ?? path;
  const match = filename.match(/(?:^|[._-])(fp16|bf16|fp32)(?=[.-])/i);
  return match?.[1].toLowerCase() ?? 'default';
}

const WEIGHT_CACHE = 'neuron-atlas-weights';

/** Downloads with progress, and keeps a copy so the next visit starts without the wait. */
async function downloadWeights(url: string, onProgress: (received: number, total: number) => void): Promise<ArrayBuffer> {
  const cache = await globalThis.caches?.open(WEIGHT_CACHE).catch(() => undefined);
  const cached = await cache?.match(url).catch(() => undefined);
  const response = cached ?? await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${url.split('/').pop()} (${response.status})`);
  const total = Number(response.headers.get('content-length')) || 0;
  if (!response.body) return response.arrayBuffer();

  const chunks: Uint8Array[] = [];
  let received = 0;
  let reported = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (received - reported > 1_000_000) {
      reported = received;
      onProgress(received, total);
    }
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  if (cache && !cached) {
    // A full disk or private window is not a reason to fail: the weights are already in memory.
    await cache.put(url, new Response(bytes, { headers: { 'content-length': String(received) } })).catch(() => {});
  }
  return bytes.buffer;
}

export async function loadRepoWeights(repoId: string, onProgress?: (receivedBytes: number, totalBytes: number) => void): Promise<LoadedWeights> {
  const api = `https://huggingface.co/api/models/${encodeURIComponent(repoId).replace(/%2F/g, '/')}`;
  const metaResponse = await fetch(api);
  if (!metaResponse.ok) throw new Error(`Could not inspect ${repoId} (${metaResponse.status})`);
  const meta = await metaResponse.json() as { siblings?: Array<{ rfilename: string }> };
  const siblings = meta.siblings?.map((s) => s.rfilename) ?? [];
  const allWeightFiles = siblings.filter(isSafetensorsPath).filter((p) => !p.includes('consolidated'));
  if (!allWeightFiles.length) throw new Error(`${repoId} does not publish .safetensors weights`);

  let weightFiles: string[];
  const indexPath = allWeightFiles.includes('model.safetensors')
    ? undefined
    : siblings.filter(isShardIndexPath).sort((a, b) => shardIndexPriority(a) - shardIndexPriority(b))[0];
  if (allWeightFiles.includes('model.safetensors')) {
    weightFiles = ['model.safetensors'];
  } else if (indexPath) {
    const indexResponse = await fetch(`https://huggingface.co/${repoId}/resolve/main/${indexPath}`);
    if (!indexResponse.ok) throw new Error(`Could not download ${indexPath} (${indexResponse.status})`);
    const index = await indexResponse.json() as { weight_map?: Record<string, string> };
    const indexDir = indexPath.includes('/') ? indexPath.slice(0, indexPath.lastIndexOf('/') + 1) : '';
    weightFiles = [...new Set(Object.values(index.weight_map ?? {}))]
      .map((shard) => shard.includes('/') ? shard : indexDir + shard)
      .sort();
  } else {
    weightFiles = chooseIndexlessWeights(allWeightFiles, repoId);
  }

  const tensors = new Map<string, TensorData>();
  const loadedFiles: string[] = [];
  let finished = 0;
  for (const [i, path] of weightFiles.entries()) {
    const buffer = await downloadWeights(
      `https://huggingface.co/${repoId}/resolve/main/${path}`,
      // Shards are close to equal in size, so the first one is a fair guide to the total.
      (received, total) => onProgress?.(finished + received, total ? finished + total * (weightFiles.length - i) : 0),
    );
    finished += buffer.byteLength;
    await parseSafetensors(buffer, tensors);
    loadedFiles.push(path);
  }
  return { tensors, parameterCount: totalParameters(tensors), files: loadedFiles };
}
