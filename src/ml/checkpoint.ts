import type { UploadedFile } from '../types';
import { isPickledTensor, unpickle, type PickledTensor, type Storage } from './pickle';

/** Somewhere bytes can be read from in pieces: a file on disk, or a URL. */
export interface ByteSource {
  size: number;
  read(start: number, end: number, onBytes?: (count: number) => void): Promise<Uint8Array>;
}

export interface TensorEntry {
  dtype: string;
  shape: number[];
  source: ByteSource;
  start: number;
  bytes: number;
}

export interface RawTensor {
  dtype: string;
  shape: number[];
  bytes: Uint8Array;
}

const BYTES: Record<string, number> = { F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U8: 1, BOOL: 1 };
const count = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

/** Causal masks and rotary tables some checkpoints carry. Not parameters, and never needed. */
const isBuffer = (name: string) => /(attn(\.attention)?|attention)\.(bias|masked_bias)$|inv_freq$/.test(name);

const PIECE = 8 * 1024 * 1024;
const GAP = 256 * 1024;
const PARALLEL = 8;

export class Checkpoint {
  constructor(readonly files: string[], readonly entries: Map<string, TensorEntry>) {}

  get parameterCount(): number {
    const seen = new Set<string>();
    const sources = new Map<ByteSource, number>();
    let total = 0;
    for (const [name, entry] of this.entries) {
      if (isBuffer(name)) continue;
      // Tied weights point at the same bytes under two names.
      if (!sources.has(entry.source)) sources.set(entry.source, sources.size);
      const key = `${sources.get(entry.source)}:${entry.start}`;
      if (seen.has(key)) continue;
      seen.add(key);
      total += count(entry.shape);
    }
    return total;
  }

  bytesOf(names: string[]): number {
    return names.reduce((sum, name) => sum + (this.entries.get(name)?.bytes ?? 0), 0);
  }

  /** Reads just the named tensors: neighbours are joined, big ranges split, and pieces fetched in parallel. */
  async fetch(names: string[], onProgress?: (received: number, total: number) => void): Promise<Map<string, RawTensor>> {
    const bySource = new Map<ByteSource, Array<[string, TensorEntry]>>();
    for (const name of new Set(names)) {
      const entry = this.entries.get(name);
      if (!entry) throw new Error(`The model is missing the weight ${name}`);
      const list = bySource.get(entry.source);
      if (list) list.push([name, entry]);
      else bySource.set(entry.source, [[name, entry]]);
    }

    const out = new Map<string, RawTensor>();
    const jobs: Array<() => Promise<void>> = [];
    let total = 0;
    let received = 0;
    for (const [source, list] of bySource) {
      list.sort((a, b) => a[1].start - b[1].start);
      for (let i = 0; i < list.length;) {
        const start = list[i][1].start;
        let end = start;
        let j = i;
        for (; j < list.length && list[j][1].start <= end + GAP; j++) end = Math.max(end, list[j][1].start + list[j][1].bytes);
        // Same alignment as in the file, so aligned tensors can be used without copying.
        const lead = start % 8;
        const block = new Uint8Array(lead + end - start);
        total += end - start;
        for (let from = start; from < end; from += PIECE) {
          const to = Math.min(end, from + PIECE);
          jobs.push(async () => {
            block.set(await source.read(from, to, (n) => {
              received += n;
              onProgress?.(received, total);
            }), lead + from - start);
          });
        }
        for (; i < j; i++) {
          const [name, entry] = list[i];
          out.set(name, { dtype: entry.dtype, shape: entry.shape, bytes: block.subarray(lead + entry.start - start, lead + entry.start - start + entry.bytes) });
        }
      }
    }
    let next = 0;
    await Promise.all(Array.from({ length: PARALLEL }, async () => {
      while (next < jobs.length) await jobs[next++]();
    }));
    return out;
  }
}

/** A tensor as numbers. Shares memory with the file when it can. */
export function toFloat32(tensor: RawTensor): Float32Array<ArrayBuffer> {
  const size = BYTES[tensor.dtype];
  const n = count(tensor.shape);
  let { bytes } = tensor;
  if (bytes.byteOffset % size) bytes = bytes.slice();
  const args = [bytes.buffer as ArrayBuffer, bytes.byteOffset, n] as const;
  switch (tensor.dtype) {
    case 'F32': return new Float32Array(...args);
    case 'F64': return Float32Array.from(new Float64Array(...args));
    case 'F16': { const table = halfTable(); const src = new Uint16Array(...args); const out = new Float32Array(n); for (let i = 0; i < n; i++) out[i] = table[src[i]]; return out; }
    case 'BF16': { const src = new Uint16Array(...args); const out = new Uint32Array(n); for (let i = 0; i < n; i++) out[i] = src[i] << 16; return new Float32Array(out.buffer); }
    default: throw new Error(`Weights stored as ${tensor.dtype} are not supported. Use a float32, float16 or bfloat16 version of this model.`);
  }
}

let halves: Float32Array | undefined;
function halfTable(): Float32Array {
  if (halves) return halves;
  halves = new Float32Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >> 10) & 31;
    const fraction = bits & 1023;
    halves[bits] = exponent === 0 ? sign * 2 ** -24 * fraction
      : exponent === 31 ? (fraction ? NaN : sign * Infinity)
        : sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
  }
  return halves;
}

// ---- Formats ---------------------------------------------------------------

async function indexSafetensors(source: ByteSource, entries: Map<string, TensorEntry>): Promise<void> {
  if (source.size < 8) throw new Error('This safetensors file is empty');
  // Headers of small models fit in the first read, which saves a round trip.
  let head = await source.read(0, Math.min(source.size, 256 * 1024));
  const length = Number(new DataView(head.buffer, head.byteOffset).getBigUint64(0, true));
  if (length <= 0 || length > source.size - 8) throw new Error('This safetensors file has a damaged header');
  if (head.length < 8 + length) head = await source.read(0, 8 + length);
  const header = JSON.parse(new TextDecoder().decode(head.subarray(8, 8 + length))) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  for (const [name, item] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    if (entries.has(name)) throw new Error(`The weight ${name} appears in more than one file`);
    entries.set(name, { dtype: item.dtype, shape: item.shape, source, start: 8 + length + item.data_offsets[0], bytes: item.data_offsets[1] - item.data_offsets[0] });
  }
}

function addPickled(state: unknown, locate: (storage: Storage) => number, source: ByteSource, entries: Map<string, TensorEntry>) {
  let tensors = state;
  if (tensors instanceof Map && ![...tensors.values()].some(isPickledTensor)) {
    tensors = [...tensors.values()].find((value) => value instanceof Map && [...value.values()].some(isPickledTensor));
  }
  if (!(tensors instanceof Map)) throw new Error('No weights were found in this PyTorch file');
  for (const [name, value] of tensors as Map<string, PickledTensor>) {
    if (!isPickledTensor(value)) continue;
    let expected = 1;
    for (let d = value.shape.length - 1; d >= 0; d--) {
      if (value.shape[d] !== 1 && value.stride[d] !== expected) throw new Error(`The weight ${name} is stored in an unusual order`);
      expected *= value.shape[d];
    }
    const size = BYTES[value.storage.dtype];
    if (!size) continue;
    entries.set(name, { dtype: value.storage.dtype, shape: value.shape, source, start: locate(value.storage) + value.offset * size, bytes: count(value.shape) * size });
  }
}

async function indexPytorch(source: ByteSource, entries: Map<string, TensorEntry>): Promise<void> {
  const magic = await source.read(0, 4);
  if (magic[0] === 0x50 && magic[1] === 0x4b) return indexPytorchZip(source, entries);

  // Before 2020: five pickles in a row, then each storage as a length and its bytes.
  const load = (head: Uint8Array) => {
    const values: unknown[] = [];
    let end = 0;
    for (let i = 0; i < 5; i++) {
      const step = unpickle(head, end);
      values.push(step.value);
      end = step.end;
    }
    return { state: values[3], keys: values[4] as string[], end };
  };
  let head = await source.read(0, Math.min(source.size, 1024 * 1024));
  let parsed: ReturnType<typeof load>;
  try {
    parsed = load(head);
  } catch (error) {
    if (!(error instanceof RangeError) || head.length === source.size) throw error;
    head = await source.read(0, Math.min(source.size, 16 * 1024 * 1024));
    parsed = load(head);
  }
  const sizes = new Map<string, number>();
  const visit = (value: unknown) => {
    if (value instanceof Map) value.forEach(visit);
    else if (isPickledTensor(value)) sizes.set(value.storage.key, value.storage.elements * (BYTES[value.storage.dtype] ?? 0));
  };
  visit(parsed.state);
  const starts = new Map<string, number>();
  let at = parsed.end;
  for (const key of parsed.keys) {
    starts.set(String(key), at + 8);
    at += 8 + (sizes.get(String(key)) ?? 0);
  }
  if (at !== source.size) throw new Error('This PyTorch file has an unexpected layout. Try a safetensors version of the model.');
  addPickled(parsed.state, (storage) => starts.get(storage.key)!, source, entries);
}

async function indexPytorchZip(source: ByteSource, entries: Map<string, TensorEntry>): Promise<void> {
  const tailStart = Math.max(0, source.size - 256 * 1024);
  const tail = await source.read(tailStart, source.size);
  const view = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
  let eocd = tail.length - 22;
  while (eocd >= 0 && view.getUint32(eocd, true) !== 0x06054b50) eocd--;
  if (eocd < 0) throw new Error('This PyTorch file is incomplete');
  const directoryStart = view.getUint32(eocd + 16, true);
  const directorySize = view.getUint32(eocd + 12, true);
  if (directoryStart === 0xffffffff) throw new Error('PyTorch files over 4 GB are not supported');
  const directory = directoryStart >= tailStart
    ? tail.subarray(directoryStart - tailStart, directoryStart - tailStart + directorySize)
    : await source.read(directoryStart, directoryStart + directorySize);
  const dir = new DataView(directory.buffer, directory.byteOffset, directory.byteLength);

  const records = new Map<string, { at: number; size: number; nameLength: number }>();
  for (let p = 0; p + 46 <= directory.length;) {
    const nameLength = dir.getUint16(p + 28, true);
    const name = new TextDecoder().decode(directory.subarray(p + 46, p + 46 + nameLength));
    if (dir.getUint16(p + 10, true) !== 0) throw new Error('Compressed PyTorch files are not supported');
    // Archives put everything under a folder whose name varies.
    records.set(name.slice(name.indexOf('/') + 1), { at: dir.getUint32(p + 42, true), size: dir.getUint32(p + 24, true), nameLength });
    p += 46 + nameLength + dir.getUint16(p + 30, true) + dir.getUint16(p + 32, true);
  }
  const index = records.get('data.pkl');
  if (!index) throw new Error('This file is not a PyTorch checkpoint');

  const localStart = async (record: { at: number; nameLength: number }) => {
    const local = await source.read(record.at, record.at + 30);
    return record.at + 30 + record.nameLength + new DataView(local.buffer, local.byteOffset).getUint16(28, true);
  };
  const pickleStart = await localStart(index);
  const { value } = unpickle(await source.read(pickleStart, pickleStart + index.size));

  // PyTorch pads every record to 64 bytes, so starts can be worked out without a read each. Check one, then trust it.
  const padded = (record: { at: number; nameLength: number }) => Math.ceil((record.at + 34 + record.nameLength) / 64) * 64;
  const data = [...records].filter(([name]) => name.startsWith('data/'));
  const starts = new Map<string, number>();
  const last = data[data.length - 1];
  const trusted = last && await localStart(last[1]) === padded(last[1]);
  await Promise.all(data.map(async ([name, record]) => {
    starts.set(name.slice(5), trusted ? padded(record) : await localStart(record));
  }));
  addPickled(value, (storage) => {
    const start = starts.get(storage.key);
    if (start === undefined) throw new Error('This PyTorch file is missing some of its weights');
    return start;
  }, source, entries);
}

async function openFiles(files: Array<{ path: string; source: ByteSource }>): Promise<Checkpoint> {
  const entries = new Map<string, TensorEntry>();
  await Promise.all(files.map(({ path, source }) => (path.endsWith('.safetensors') ? indexSafetensors : indexPytorch)(source, entries)));
  return new Checkpoint(files.map((file) => file.path), entries);
}

// ---- Choosing files --------------------------------------------------------

export function cleanRelativePath(path: string): string {
  const parts = path.replace(/\\/g, '/').replace(/^\.?\//, '').split('/').filter(Boolean);
  return parts.length > 1 ? parts.slice(1).join('/') : parts.join('/');
}

const isSafetensors = (path: string) => path.toLowerCase().endsWith('.safetensors');
const isPytorch = (path: string) => /(^|\/)(pytorch_model|consolidated|model)[^/]*\.(bin|pt|pth)$/i.test(path);
const isShardIndex = (path: string) => /\.(safetensors|bin)\.index(?:\.[^/]+)?\.json$/.test(path);
const folderOf = (path: string) => (path.includes('/') ? path.slice(0, path.lastIndexOf('/') + 1) : '');
const nameOf = (path: string) => path.split('/').pop() ?? path;

function variantOf(path: string): string {
  return /(?:^|[._-])(fp16|bf16|fp32)(?=[.-])/i.exec(nameOf(path))?.[1].toLowerCase() ?? 'default';
}

/** Picks one complete checkpoint when no index says which files belong together. */
function chooseWithoutIndex(paths: string[], where: string): string[] {
  if (paths.length === 1) return paths;
  const groups = new Map<string, { variant: string; total: number; byIndex: Map<number, string>; duplicate: boolean }>();
  for (const path of paths) {
    if (path.includes('/')) continue;
    const shard = /^(?:model|pytorch_model)(?:\.(?:fp16|bf16|fp32))?(?:-(\d{5})-of-(\d{5}))?(?:\.(?:fp16|bf16|fp32))?\.(?:safetensors|bin)$/.exec(path);
    if (!shard) continue;
    const index = Number(shard[1] ?? 0);
    const total = Number(shard[2] ?? 0);
    const variant = variantOf(path);
    const key = `${variant}/${total}`;
    const group = groups.get(key) ?? { variant, total, byIndex: new Map<number, string>(), duplicate: false };
    group.duplicate ||= group.byIndex.has(index);
    group.byIndex.set(index, path);
    groups.set(key, group);
  }
  if (!groups.size) throw new Error(`${where} has several weight files but no index; refusing to merge unrelated checkpoints`);
  const rank = (variant: string) => ['default', 'fp32', 'fp16', 'bf16'].indexOf(variant);
  const complete = [...groups.values()]
    .filter((group) => !group.duplicate && (group.total === 0 ? group.byIndex.size === 1 : group.byIndex.size === group.total))
    .sort((a, b) => rank(a.variant) - rank(b.variant));
  if (!complete.length) throw new Error(`${where} has no complete set of weight files. Some shards are missing.`);
  if (complete[1]?.variant === complete[0].variant) throw new Error(`${where} has more than one complete checkpoint. Choose the files for one of them.`);
  return [...complete[0].byIndex].sort((a, b) => a[0] - b[0]).map(([, path]) => path);
}

async function chooseWeightFiles(paths: string[], readText: (path: string) => Promise<string>, where: string): Promise<string[]> {
  for (const [matches, whole, extension] of [[isSafetensors, 'model.safetensors', 'safetensors'], [isPytorch, 'pytorch_model.bin', 'bin']] as const) {
    const weights = paths.filter((path) => matches(path) && !nameOf(path).startsWith('consolidated')).sort();
    if (!weights.length) continue;
    if (weights.includes(whole)) return [whole];
    const priority = (path: string) => (path.includes('/') ? 2 : 0) + (path.endsWith('.index.json') ? 0 : 1);
    const index = paths.filter((path) => isShardIndex(path) && path.includes(`.${extension}.index`)).sort((a, b) => priority(a) - priority(b))[0];
    if (!index) return chooseWithoutIndex(weights, where);
    const map = (JSON.parse(await readText(index)) as { weight_map?: Record<string, string> }).weight_map ?? {};
    return [...new Set(Object.values(map))].sort().map((shard) => {
      const match = [folderOf(index) + shard, shard, folderOf(index) + nameOf(shard), nameOf(shard)].find((path) => weights.includes(path))
        ?? weights.find((path) => nameOf(path) === nameOf(shard));
      if (!match) throw new Error(`${where} is missing ${shard}, which its index lists`);
      return match;
    });
  }
  throw new Error(`${where} has no weights in .safetensors or PyTorch .bin format`);
}

// ---- Sources ---------------------------------------------------------------

function fileSource(file: File): ByteSource {
  return {
    size: file.size,
    async read(start, end, onBytes) {
      const bytes = new Uint8Array(await file.slice(start, end).arrayBuffer());
      onBytes?.(bytes.length);
      return bytes;
    },
  };
}

const CACHE = 'neuron-atlas-weights-v2';

/** Reads ranges over HTTP and keeps every piece, so reloading or resuming costs nothing. */
function urlSource(url: string, size: number): ByteSource {
  let whole: Promise<Uint8Array> | undefined;
  return {
    size,
    async read(start, end, onBytes) {
      if (whole) return (await whole).subarray(start, end);
      const cache = await globalThis.caches?.open(CACHE).catch(() => undefined);
      const key = `${url}?bytes=${start}-${end}`;
      const kept = await cache?.match(key).catch(() => undefined);
      if (kept) {
        const bytes = new Uint8Array(await kept.arrayBuffer());
        onBytes?.(bytes.length);
        return bytes;
      }
      for (let attempt = 0; ; attempt++) {
        let counted = 0;
        try {
          const response = await fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` } });
          if (response.status === 200) {
            // The host ignored the range, so this is the entire file. Keep it rather than ask again.
            whole ??= response.arrayBuffer().then((buffer) => new Uint8Array(buffer));
            return (await whole).subarray(start, end);
          }
          if (response.status !== 206) throw new Error(`Could not download ${nameOf(url)} (${response.status})`);
          const bytes = new Uint8Array(end - start);
          const reader = response.body!.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            bytes.set(value, counted);
            counted += value.length;
            onBytes?.(value.length);
          }
          if (counted !== bytes.length) throw new Error(`The download of ${nameOf(url)} was cut short`);
          // A full disk or private window is no reason to fail: the bytes are already here.
          void cache?.put(key, new Response(bytes)).catch(() => {});
          return bytes;
        } catch (error) {
          onBytes?.(-counted);
          if (attempt === 3) throw error;
          await new Promise((resolve) => setTimeout(resolve, 400 * 3 ** attempt));
        }
      }
    },
  };
}

export async function openUpload(files: UploadedFile[]): Promise<Checkpoint> {
  const byPath = new Map(files.map((item) => [cleanRelativePath(item.path), item.file]));
  const chosen = await chooseWeightFiles([...byPath.keys()], (path) => byPath.get(path)!.text(), 'This folder');
  return openFiles(chosen.map((path) => ({ path, source: fileSource(byPath.get(path)!) })));
}

export async function openRepo(repoId: string): Promise<{ checkpoint: Checkpoint; base: string; paths: string[] }> {
  // The very first version of the cache held whole files; free that space.
  void globalThis.caches?.delete('neuron-atlas-weights').catch(() => {});
  const response = await fetch(`https://huggingface.co/api/models/${repoId}?blobs=true`).catch(() => {
    throw new Error('Hugging Face can’t be reached from this page. Check your connection, or open a model folder from this computer in the model menu.');
  });
  if (response.status === 401 || response.status === 403) throw new Error(`${repoId} is private, gated, or doesn’t exist. Only public models can be loaded by name.`);
  if (!response.ok) throw new Error(`Hugging Face has no public model called “${repoId}”. Check the spelling, including the owner before the slash.`);
  const info = await response.json() as { sha?: string; siblings?: Array<{ rfilename: string; size?: number }> };
  const base = `https://huggingface.co/${repoId}/resolve/${info.sha ?? 'main'}/`;
  const sizes = new Map((info.siblings ?? []).map((item) => [item.rfilename, item.size ?? 0]));
  const paths = [...sizes.keys()];
  const chosen = await chooseWeightFiles(paths, async (path) => (await fetch(base + path)).text(), repoId);
  const checkpoint = await openFiles(chosen.map((path) => ({ path, source: urlSource(base + path, sizes.get(path)!) })));
  return { checkpoint, base, paths };
}
