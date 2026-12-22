/// <reference lib="webworker" />
import { analyzeModel } from '../ml/analyzeModel';
import type { Baseline } from '../ml/analyze';
import { cleanRelativePath, openRepo, openUpload, type Checkpoint } from '../ml/checkpoint';
import { CpuEngine } from '../ml/cpuEngine';
import { Explainer } from '../ml/effects';
import { MAX_TOKENS, runSentences, type Engine } from '../ml/engine';
import { GpuEngine } from '../ml/gpuEngine';
import { loadWeights, modelSpecFromConfig, type Weights } from '../ml/model';
import { openTokenizer, type TextCodec } from '../ml/tokenizer';
import type { ModelSource, ModelSpec, WorkerInMessage, WorkerOutMessage } from '../types';

function post(message: WorkerOutMessage, transfer: Transferable[] = []) {
  (self as DedicatedWorkerGlobalScope).postMessage(message, transfer);
}

function progress(detail: string, value: number) {
  post({ type: 'progress', detail, progress: Math.max(0, Math.min(1, value)) });
}

const megabytes = (bytes: number) => Math.round(bytes / 1e6).toLocaleString('en-US');
const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

interface Session {
  spec: ModelSpec;
  weights: Weights;
  engine: Engine;
  codec: TextCodec;
  explainer: Explainer;
  baseline: Baseline;
  maxTokens: number;
}

let session: Session | null = null;

async function open(source: ModelSource): Promise<{ name: string; checkpoint: Checkpoint; read: (file: string) => Promise<string | undefined> }> {
  if (source.kind === 'repo') {
    const { checkpoint, base, paths } = await openRepo(source.repoId);
    return {
      name: source.repoId,
      checkpoint,
      async read(file) {
        if (!paths.includes(file)) return undefined;
        const response = await fetch(base + file);
        if (!response.ok) throw new Error(`Could not download ${file} (${response.status})`);
        return response.text();
      },
    };
  }
  const { files } = source;
  const parts = files[0]?.path.split('/').filter(Boolean) ?? [];
  return {
    name: parts.length > 1 ? parts[0] : 'Local model',
    checkpoint: await openUpload(files),
    async read(file) {
      const matches = files.filter((item) => cleanRelativePath(item.path).split('/').pop() === file);
      return matches.sort((a, b) => a.path.length - b.path.length)[0]?.file.text();
    },
  };
}

async function load(source: ModelSource, known?: Baseline) {
  const warnings: string[] = [];
  progress(source.kind === 'files' ? 'Reading the model files' : `Finding ${source.repoId}`, 0.01);
  const { name, checkpoint, read } = await open(source);
  const config = await read('config.json');
  if (!config) throw new Error('There is no config.json next to the weights, so the model’s shape is unknown');
  const spec = modelSpecFromConfig(JSON.parse(config) as Record<string, unknown>, checkpoint.parameterCount, name);
  if (spec.parameterCount > 700_000_000) warnings.push(`This model has ${Math.round(spec.parameterCount / 1e6)}M parameters. Models this large can run out of browser memory.`);

  const verb = source.kind === 'files' ? 'Reading' : 'Downloading';
  let shown = 0;
  const [weights, codec] = await Promise.all([
    loadWeights(spec, checkpoint, (received, total) => {
      if (received - shown < 500_000 && received < total) return;
      shown = received;
      progress(`${verb} weights, ${megabytes(received)} of ${megabytes(total)} MB`, 0.02 + 0.83 * (received / total));
    }),
    openTokenizer(read),
  ]);

  const maxTokens = Math.min(MAX_TOKENS, spec.maxSequence);
  progress('Starting the model', 0.86);
  let engine: Engine;
  try {
    engine = await GpuEngine.create(spec, weights);
    // A driver that miscalculates would otherwise fill the atlas with NaN and look like a real result.
    const trial = await runSentences(spec, weights, engine, [codec.encode('A quick check of the GPU.', maxTokens).ids]);
    if (!trial.activations.every(Number.isFinite)) throw new Error('The GPU returned invalid numbers');
  } catch (error) {
    console.info('Using the CPU:', messageOf(error));
    warnings.push('WebGPU isn’t usable in this browser, so the model runs on the CPU. It works, but it is slower.');
    engine = new CpuEngine(spec, weights);
  }

  const explainer = new Explainer(spec, weights, async () => (
    weights.tied ? weights.embeddings : (await checkpoint.fetch([weights.unembedding])).get(weights.unembedding)!
  ), codec.text);
  const opened = { spec, weights, engine, codec, explainer, maxTokens };
  if (known) {
    session = { ...opened, baseline: known };
    post({ type: 'ready', backend: engine.backend });
    return;
  }
  progress('Reading the test sentences', 0.88);
  const atlas = await analyzeModel(spec, weights, engine, codec, maxTokens, {
    warnings,
    onProgress: (fraction) => progress('Reading the test sentences', 0.88 + 0.1 * fraction),
  });
  session = { ...opened, baseline: atlas.baseline };
  post({ type: 'atlas', atlas });
}

/** Responses at every token. The model is causal, so each one reflects only the words up to that point. */
async function read(id: number, text: string) {
  if (!session) throw new Error('The model is not loaded yet.');
  const { spec, weights, engine, codec, baseline, maxTokens } = session;
  const { ids, lead } = codec.encode(text, maxTokens);
  if (ids.length <= lead) throw new Error('Type at least one word.');
  const { activations } = await runSentences(spec, weights, engine, [ids], { everyToken: true });
  const neurons = spec.layerCount * spec.intermediateSize;
  const responses = activations.slice(lead * neurons);
  for (let i = 0; i < responses.length; i++) {
    const n = i % neurons;
    responses[i] = (responses[i] - baseline.mean[n]) / baseline.sd[n];
  }
  post({ type: 'reading', id, reading: { text, tokens: ids.slice(lead).map(codec.text), responses } }, [responses.buffer]);
}

// One job at a time, in order.
let queue: Promise<void> = Promise.resolve();

self.onmessage = (event: MessageEvent<WorkerInMessage>) => {
  const message = event.data;
  queue = queue.then(async () => {
    switch (message.type) {
      case 'load':
        return load(message.source, message.baseline).catch((error) => post({ type: 'error', error: messageOf(error) }));
      case 'read':
        return read(message.id, message.text).catch((error) => post({ type: 'read-error', id: message.id, error: messageOf(error) }));
      case 'explain':
        if (session) post({ type: 'explanation', neuron: message.neuron, explanation: (await session.explainer.explain([message.neuron]))[0] });
    }
  });
};
