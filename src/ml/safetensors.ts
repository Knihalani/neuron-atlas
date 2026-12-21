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

interface NumberedShard {
  path: string;
  directory: string;
  prefix: string;
  variant: string;
  index: number;
  total: number;
}

function parseNumberedShard(path: string): NumberedShard | null {
  const filename = path.split('/').pop() ?? path;
  const match = filename.match(/^(.*)-(\d+)-of-(\d+)((?:\.(?:fp16|bf16|fp32))?)\.safetensors$/i);
  if (!match) return null;
  let prefix = match[1];
  let variant = match[4] ? match[4].slice(1).toLowerCase() : 'default';
  const prefixPrecision = prefix.match(/^(.*?)[._-](fp16|bf16|fp32)$/i);
  if (prefixPrecision) {
    prefix = prefixPrecision[1];
    variant = prefixPrecision[2].toLowerCase();
  }
  return {
    path,
    directory: path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '',
    prefix,
    variant,
    index: Number(match[2]),
    total: Number(match[3]),
  };
}

function shardPriority(variant: string): number {
  return ['default', 'fp32', 'fp16', 'bf16'].indexOf(variant);
}

function prefixPriority(prefix: string): number {
  return ['model', 'pytorch_model', 'weights'].indexOf(prefix);
}

function completeNumberedShardSet(paths: string[], description: string): string[] | null {
  interface Group {
    directory: string;
    prefix: string;
    variant: string;
    total: number;
    byIndex: Map<number, string>;
  }
  const groups = new Map<string, Group>();
  let sawNumbered = false;
  for (const path of paths) {
    const shard = parseNumberedShard(path);
    if (!shard) continue;
    sawNumbered = true;
    const key = `${shard.directory}\0${shard.prefix}\0${shard.variant}\0${shard.total}`;
    if (!groups.has(key)) {
      groups.set(key, { directory: shard.directory, prefix: shard.prefix, variant: shard.variant, total: shard.total, byIndex: new Map() });
    }
    groups.get(key)!.byIndex.set(shard.index, shard.path);
  }
  if (!sawNumbered) return null;

  const complete = [...groups.values()]
    .filter((group) => group.total > 0 && group.byIndex.size === group.total && [...group.byIndex.keys()].every((index) => index >= 1 && index <= group.total));
  if (!complete.length) {
    throw new Error(`${description} contains numbered safetensors shards but no complete shard set`);
  }
  const coreRank = (group: Group) => [
    group.directory ? 1 : 0,
    prefixPriority(group.prefix) === -1 ? 10 : prefixPriority(group.prefix),
    shardPriority(group.variant) === -1 ? 10 : shardPriority(group.variant),
  ].join('\0');
  complete.sort((a, b) => {
    const rank = coreRank(a).localeCompare(coreRank(b));
    if (rank) return rank;
    return `${a.directory}\0${a.prefix}\0${a.variant}`.localeCompare(`${b.directory}\0${b.prefix}\0${b.variant}`);
  });
  const best = complete[0];
  if (complete.filter((group) => coreRank(group) === coreRank(best)).length > 1) {
    throw new Error(`${description} contains multiple complete indexless checkpoint groups; select the intended checkpoint files directly`);
  }
  return [...best.byIndex.keys()].sort((a, b) => a - b).map((index) => best.byIndex.get(index)!);
}

function chooseIndexlessWeights(paths: string[], description: string): string[] {
  if (paths.includes('model.safetensors')) return ['model.safetensors'];
  if (paths.length === 1) return paths;

  const numbered = completeNumberedShardSet(paths, description);
  if (numbered) return numbered;

  const groups = new Map<string, string[]>();
  for (const path of paths) {
    if (!isCanonicalShardPath(path)) continue;
    const directory = path.includes('/') ? path.slice(0, path.lastIndexOf('/')) : '';
    groups.set(directory, [...(groups.get(directory) ?? []), path]);
  }
  if (!groups.size) {
    throw new Error(`${description} contains multiple safetensors files but no model shard index; refusing to merge unrelated checkpoints`);
  }
  let group = groups.get('');
  if (!group) {
    if (groups.size > 1) {
      throw new Error(`${description} contains multiple indexless checkpoint groups; select the intended checkpoint files directly`);
    }
    group = [...groups.values()][0];
  }
  return consistentShardSet(group.sort());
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

function consistentShardSet(paths: string[]): string[] {
  const groups = new Map<string, string[]>();
  for (const path of paths) {
    const variant = precisionVariant(path);
    groups.set(variant, [...(groups.get(variant) ?? []), path]);
  }
  if (groups.size <= 1) return paths;
  for (const variant of ['default', 'fp32', 'fp16', 'bf16']) {
    const group = groups.get(variant);
    if (group) return group.sort();
  }
  return [...groups.values()][0].sort();
}

export async function loadRepoWeights(repoId: string, onProgress?: (detail: string) => void): Promise<LoadedWeights> {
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
  for (const [i, path] of weightFiles.entries()) {
    onProgress?.(`Downloading ${path} (${i + 1}/${weightFiles.length})`);
    const response = await fetch(`https://huggingface.co/${repoId}/resolve/main/${path}`);
    if (!response.ok) throw new Error(`Could not download ${path} (${response.status})`);
    await parseSafetensors(await response.arrayBuffer(), tensors);
    loadedFiles.push(path);
  }
  return { tensors, parameterCount: totalParameters(tensors), files: loadedFiles };
}
