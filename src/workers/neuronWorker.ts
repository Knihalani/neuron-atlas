/// <reference lib="webworker" />
import { AutoTokenizer, PreTrainedTokenizer, env } from '@huggingface/transformers';
import { PROBES } from '../probes';
import type { ModelSource, ModelSpec, UploadedFile, WorkerInMessage, WorkerOutMessage } from '../types';
import { buildAtlas, measureBaseline, outputNorms, toResponses, type Baseline } from '../ml/analyze';
import { CpuTransformerEngine } from '../ml/cpuEngine';
import { arrangeWeights, modelSpecFromConfig } from '../ml/model';
import { loadRepoWeights, loadUploadedWeights } from '../ml/safetensors';
import { WebGpuTransformerEngine } from '../ml/webgpuEngine';

const MAX_TOKENS = 64;

function post(message: WorkerOutMessage) {
  (self as DedicatedWorkerGlobalScope).postMessage(message);
}

function progress(detail: string, value: number) {
  post({ type: 'progress', detail, progress: Math.max(0, Math.min(1, value)) });
}

const megabytes = (bytes: number) => Math.round(bytes / 1e6).toLocaleString('en-US');

function cleanRelativePath(path: string): string {
  const normalized = path.replace(/\\/g, '/').replace(/^\.?\//, '');
  const parts = normalized.split('/').filter(Boolean);
  return parts.length > 1 ? parts.slice(1).join('/') : normalized;
}

function installUploadedCache(files: UploadedFile[]) {
  const fileMap = new Map<string, File>();
  for (const uploaded of files) {
    const clean = cleanRelativePath(uploaded.path);
    fileMap.set(clean, uploaded.file);
    fileMap.set(uploaded.path.replace(/\\/g, '/').replace(/^\.?\//, ''), uploaded.file);
  }

  const resolve = (request: string): File | undefined => {
    const withoutQuery = request.split('?')[0].replace(/\\/g, '/');
    const decoded = decodeURIComponent(withoutQuery);
    const resolveIndex = decoded.indexOf('/resolve/main/');
    const modelIndex = decoded.indexOf('/models/uploaded/model/');
    const candidates = [
      decoded.replace(/^\/+/, ''),
      resolveIndex >= 0 ? decoded.slice(resolveIndex + '/resolve/main/'.length) : decoded,
      modelIndex >= 0 ? decoded.slice(modelIndex + '/models/uploaded/model/'.length) : decoded,
    ];
    for (const candidate of candidates) {
      const clean = candidate.replace(/^\/+/, '');
      const exact = fileMap.get(clean);
      if (exact) return exact;
    }
    for (const [path, file] of fileMap) {
      if (decoded.endsWith(`/${path}`) || decoded === path) return file;
    }
    return undefined;
  };

  env.useCustomCache = true;
  env.useBrowserCache = false;
  env.allowRemoteModels = false;
  env.customCache = {
    async match(request: string) {
      const file = resolve(String(request));
      if (!file) return undefined;
      return new Response(file, {
        headers: {
          'content-length': String(file.size),
          'content-type': file.type || 'application/octet-stream',
        },
      });
    },
    async put() {},
  };
}

async function readUploadedConfig(files: UploadedFile[]): Promise<Record<string, unknown>> {
  const cleaned = new Map(files.map((f) => [cleanRelativePath(f.path), f.file]));
  const configPath = [...cleaned.keys()].find((path) => path.endsWith('config.json') && !path.includes('generation_config'));
  if (!configPath) throw new Error('No config.json found in the upload');
  return JSON.parse(await cleaned.get(configPath)!.text()) as Record<string, unknown>;
}

async function readRepoConfig(repoId: string): Promise<Record<string, unknown>> {
  const response = await fetch(`https://huggingface.co/${repoId}/resolve/main/config.json`);
  if (!response.ok) throw new Error(`Hugging Face has no readable model called “${repoId}”. Check the spelling, including the owner before the slash.`);
  return response.json() as Promise<Record<string, unknown>>;
}

function uploadedNamedFile(uploaded: UploadedFile[], name: string): File | undefined {
  return uploaded.find((item) => cleanRelativePath(item.path).split('/').pop() === name)?.file;
}

async function tokenizerJsonFallback(uploaded: UploadedFile[] | null, repoId: string, originalError: unknown) {
  let tokenizerText: string | undefined;
  let configText: string | undefined;
  if (uploaded) {
    tokenizerText = await uploadedNamedFile(uploaded, 'tokenizer.json')?.text();
    configText = await uploadedNamedFile(uploaded, 'tokenizer_config.json')?.text();
  } else {
    const tokenizerResponse = await fetch(`https://huggingface.co/${repoId}/resolve/main/tokenizer.json`);
    if (tokenizerResponse.ok) tokenizerText = await tokenizerResponse.text();
    const configResponse = await fetch(`https://huggingface.co/${repoId}/resolve/main/tokenizer_config.json`);
    if (configResponse.ok) configText = await configResponse.text();
  }
  if (!tokenizerText) throw originalError;
  return new PreTrainedTokenizer(JSON.parse(tokenizerText), configText ? JSON.parse(configText) : {});
}

async function loadTokenizer(uploaded: UploadedFile[] | null, repoId: string) {
  if (uploaded) {
    installUploadedCache(uploaded);
    env.allowLocalModels = true;
    try {
      return await AutoTokenizer.from_pretrained('uploaded/model', { local_files_only: true });
    } catch (error) {
      return tokenizerJsonFallback(uploaded, repoId, error);
    }
  }
  env.useCustomCache = false;
  env.useBrowserCache = true;
  env.allowLocalModels = false;
  env.allowRemoteModels = true;
  try {
    return await AutoTokenizer.from_pretrained(repoId);
  } catch (error) {
    return tokenizerJsonFallback(null, repoId, error);
  }
}

function encodePrompt(tokenizer: Awaited<ReturnType<typeof loadTokenizer>>, text: string, maxSequence: number): number[] {
  const encoded = tokenizer.encode(text, { add_special_tokens: false });
  return encoded.slice(0, maxSequence);
}

interface Session {
  spec: ModelSpec;
  engine: CpuTransformerEngine | WebGpuTransformerEngine;
  tokenizer: Awaited<ReturnType<typeof loadTokenizer>>;
  baseline: Baseline;
  maxTokens: number;
}

let session: Session | null = null;

function sourceName(source: ModelSource): string {
  if (source.kind === 'repo') return source.repoId;
  const folder = source.files[0]?.path.split('/').filter(Boolean);
  return folder && folder.length > 1 ? folder[0] : 'Local model';
}

async function load(source: ModelSource, known?: Baseline) {
  const warnings: string[] = [];
  const files = source.kind === 'files' ? source.files : null;
  const name = sourceName(source);
  progress(files ? 'Reading the model files' : `Finding ${name}`, 0.01);

  const config = files ? await readUploadedConfig(files) : await readRepoConfig(name);
  const loaded = files
    ? await loadUploadedWeights(files)
    : await loadRepoWeights(name, (received, total) => progress(
      total ? `Downloading weights, ${megabytes(received)} of ${megabytes(total)} MB` : `Downloading weights, ${megabytes(received)} MB`,
      total ? 0.02 + 0.5 * (received / total) : 0.2,
    ));

  const spec = modelSpecFromConfig(config, loaded.parameterCount, name);
  if (spec.parameterCount > 160_000_000) {
    warnings.push(`This model has ${(spec.parameterCount / 1e6).toFixed(0)}M parameters. Models over about 160M can run out of browser memory.`);
  }
  progress('Preparing the weights', 0.54);
  const weights = arrangeWeights(spec, loaded.tensors);
  progress('Loading the tokenizer', 0.57);
  const tokenizer = await loadTokenizer(files, name);

  progress('Starting the model', 0.6);
  let engine: Session['engine'];
  try {
    engine = await WebGpuTransformerEngine.create(spec, weights);
    // A driver that miscalculates would otherwise fill the whole atlas with NaN and look like a real result.
    const trial = await engine.forward(encodePrompt(tokenizer, PROBES[0].prompt, MAX_TOKENS));
    if (!trial.activations.every(Number.isFinite)) throw new Error('The GPU returned invalid numbers');
  } catch {
    warnings.push('WebGPU isn’t usable in this browser, so the model runs on the CPU. It works, but it is slower.');
    engine = new CpuTransformerEngine(spec, weights);
  }
  const maxTokens = Math.min(MAX_TOKENS, spec.maxSequence);

  if (known) {
    session = { spec, engine, tokenizer, baseline: known, maxTokens };
    post({ type: 'ready', backend: engine.backend });
    return;
  }

  const neurons = spec.layerCount * spec.intermediateSize;
  const activations = new Float32Array(neurons * PROBES.length);
  for (const [p, probe] of PROBES.entries()) {
    progress(`Reading test sentence ${p + 1} of ${PROBES.length}`, 0.62 + 0.35 * (p / PROBES.length));
    const tokens = encodePrompt(tokenizer, probe.prompt, maxTokens);
    if (!tokens.length) throw new Error(`The tokenizer produced nothing for “${probe.prompt}”.`);
    const captured = (await engine.forward(tokens)).activations;
    if (captured.length !== neurons) throw new Error(`Expected ${neurons} activations but the model returned ${captured.length}.`);
    for (let n = 0; n < neurons; n++) activations[n * PROBES.length + p] = captured[n];
  }

  progress('Sorting neurons by concept', 0.98);
  const baseline = measureBaseline(activations, neurons, PROBES.length);
  const atlas = buildAtlas({
    model: spec,
    responses: toResponses(activations, neurons, PROBES.length, baseline),
    norms: outputNorms(weights, spec),
    baseline,
    backend: engine.backend,
    warnings,
  });
  session = { spec, engine, tokenizer, baseline, maxTokens };
  post({ type: 'atlas', atlas });
}

/** Responses at every token. The model is causal, so each one reflects only the words up to that point. */
async function read(id: number, text: string) {
  if (!session) throw new Error('The model is not loaded yet.');
  const { engine, tokenizer, baseline, spec, maxTokens } = session;
  const ids = encodePrompt(tokenizer, text, maxTokens);
  if (!ids.length) throw new Error('Type at least one word.');
  const neurons = spec.layerCount * spec.intermediateSize;
  const raw = (await engine.forward(ids, true)).tokenActivations!;
  for (let t = 0; t < ids.length; t++) {
    for (let n = 0; n < neurons; n++) raw[t * neurons + n] = (raw[t * neurons + n] - baseline.mean[n]) / baseline.sd[n];
  }
  const tokens = ids.map((token) => tokenizer.decode([token]));
  post({ type: 'reading', id, reading: { text, tokens, responses: raw } });
}

const messageOf = (error: unknown) => error instanceof Error ? error.message : String(error);

// One job at a time: the WebGPU engine shares its buffers between passes.
let queue: Promise<void> = Promise.resolve();

self.onmessage = (event: MessageEvent<WorkerInMessage>) => {
  const message = event.data;
  queue = queue.then(async () => {
    if (message.type === 'load') {
      await load(message.source, message.baseline).catch((error) => post({ type: 'error', error: messageOf(error) }));
    } else {
      await read(message.id, message.text).catch((error) => post({ type: 'read-error', id: message.id, error: messageOf(error) }));
    }
  });
};
