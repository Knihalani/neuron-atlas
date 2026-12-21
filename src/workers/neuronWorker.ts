/// <reference lib="webworker" />
import { AutoTokenizer, PreTrainedTokenizer, env } from '@huggingface/transformers';
import { FEATURES, PROBES, featureById } from '../probes';
import type { AnalysisResult, ClusterRecord, ModelSpec, NeuronRecord, Probe, UploadedFile, WorkerInMessage } from '../types';
import { loadRepoWeights, loadUploadedWeights } from '../ml/safetensors';
import { arrangeWeights, modelSpecFromConfig, type RuntimeWeights } from '../ml/model';
import { CpuTransformerEngine } from '../ml/cpuEngine';
import { WebGpuTransformerEngine } from '../ml/webgpuEngine';
import { kmeans, projectPca, standardizeColumns, zScoreMatrix } from '../ml/analysisMath';

interface Engine {
  backend: 'webgpu' | 'cpu';
  forward(inputIds: number[]): Promise<{ activations: Float32Array }> | { activations: Float32Array };
}

function post(message: unknown) {
  (self as DedicatedWorkerGlobalScope).postMessage(message);
}

function progress(stage: string, detail: string, value: number) {
  post({ type: 'progress', stage, detail, progress: Math.max(0, Math.min(1, value)) });
}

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
  if (!response.ok) throw new Error(`Could not download config.json for ${repoId}`);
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

function groupsByFeature(probes: Probe[]): Map<string, { positive: number[]; negative: number[] }> {
  const groups = new Map<string, { positive: number[]; negative: number[] }>();
  for (const feature of FEATURES) groups.set(feature.id, { positive: [], negative: [] });
  probes.forEach((probe, index) => {
    const group = groups.get(probe.feature);
    if (!group) return;
    if (probe.polarity === 1) group.positive.push(index);
    else group.negative.push(index);
  });
  return groups;
}

function meanAt(matrix: Float32Array, row: number, cols: number, indexes: number[]): number {
  if (!indexes.length) return 0;
  let sum = 0;
  for (const index of indexes) sum += matrix[row * cols + index];
  return sum / indexes.length;
}

function dotRange(a: Float32Array, aOffset: number, b: Float32Array, bOffset: number, count: number): number {
  let sum = 0;
  for (let i = 0; i < count; i++) sum += a[aOffset + i] * b[bOffset + i];
  return sum;
}

function neuronDownNorm(weights: RuntimeWeights, spec: ModelSpec, layer: number, unit: number): number {
  const down = weights.layers[layer].downWeight;
  const offset = unit * spec.hiddenSize;
  let sum = 0;
  for (let i = 0; i < spec.hiddenSize; i++) sum += down[offset + i] * down[offset + i];
  return Math.sqrt(sum);
}

function analyzeActivations(
  activationMatrix: Float32Array,
  probeMatrix: Float32Array,
  probes: Probe[],
  spec: ModelSpec,
  weights: RuntimeWeights,
  elapsedMs: number,
  backend: 'webgpu' | 'cpu',
  warnings: string[],
): AnalysisResult {
  const neuronCount = spec.layerCount * spec.intermediateSize;
  const probeCount = probes.length;
  const featureCount = FEATURES.length;
  const z = zScoreMatrix(activationMatrix, neuronCount, probeCount);
  const featureMatrix = new Float32Array(neuronCount * featureCount);
  const groups = groupsByFeature(probes);

  FEATURES.forEach((feature, featureIndex) => {
    const group = groups.get(feature.id)!;
    for (let neuron = 0; neuron < neuronCount; neuron++) {
      const positive = meanAt(z, neuron, probeCount, group.positive);
      const negative = meanAt(z, neuron, probeCount, group.negative);
      featureMatrix[neuron * featureCount + featureIndex] = positive - negative;
    }
  });

  const standardizedProfiles = standardizeColumns(featureMatrix, neuronCount, featureCount);
  const clusterCount = Math.max(6, Math.min(18, Math.round(Math.sqrt(neuronCount / 90))));
  const clustered = kmeans(standardizedProfiles, neuronCount, featureCount, clusterCount);
  const semanticPositions = projectPca(standardizedProfiles, neuronCount, featureCount, 3);

  const neurons: NeuronRecord[] = new Array(neuronCount);
  const directNorms = new Float32Array(neuronCount);
  let maxDirect = 1e-9;
  for (let neuron = 0; neuron < neuronCount; neuron++) {
    const layer = Math.floor(neuron / spec.intermediateSize);
    const unit = neuron % spec.intermediateSize;
    const norm = neuronDownNorm(weights, spec, layer, unit);
    directNorms[neuron] = norm;
    if (norm > maxDirect) maxDirect = norm;
  }

  let maxImportance = 1e-9;
  const importanceRaw = new Float32Array(neuronCount);
  const activationMeanAbs = new Float32Array(neuronCount);
  for (let neuron = 0; neuron < neuronCount; neuron++) {
    let meanAbs = 0;
    let sum = 0;
    let sumSquares = 0;
    for (let probeIndex = 0; probeIndex < probeCount; probeIndex++) {
      const activation = activationMatrix[neuron * probeCount + probeIndex];
      meanAbs += Math.abs(activation);
      sum += activation;
      sumSquares += activation * activation;
    }
    const mean = sum / probeCount;
    const variance = Math.max(0, sumSquares / probeCount - mean * mean);
    importanceRaw[neuron] = Math.sqrt(variance);
    activationMeanAbs[neuron] = meanAbs / probeCount;
    maxImportance = Math.max(maxImportance, importanceRaw[neuron]);
  }

  const golden = 2.399963229728653;
  for (let neuron = 0; neuron < neuronCount; neuron++) {
    const layer = Math.floor(neuron / spec.intermediateSize);
    const unit = neuron % spec.intermediateSize;
    const profile = standardizedProfiles.slice(neuron * featureCount, neuron * featureCount + featureCount);
    const ranked = FEATURES.map((feature, index) => ({ feature: feature.id, score: profile[index] }))
      .sort((a, b) => Math.abs(b.score) - Math.abs(a.score));
    const best = ranked[0];
    const bestSpec = featureById(best.feature);
    const magnitude = Math.abs(best.score);
    let energy = 0;
    for (const item of ranked) energy += item.score * item.score;
    const specificity = magnitude / (Math.sqrt(energy) || 1);
    const direction = best.score >= 0 ? 'selective' : 'suppressive';
    const importance = importanceRaw[neuron] / maxImportance;
    const causal = Math.min(1, (directNorms[neuron] / maxDirect) * (0.35 + 0.65 * Math.min(1, activationMeanAbs[neuron] / 2)));
    const px = semanticPositions[neuron * 3] * 18;
    const py = semanticPositions[neuron * 3 + 1] * 18;
    const pz = semanticPositions[neuron * 3 + 2] * 18;
    const layerX = spec.layerCount === 1 ? 0 : (layer / (spec.layerCount - 1) - 0.5) * 34;
    const angle = unit * golden;
    const ring = Math.sqrt((unit % Math.max(2, spec.intermediateSize)) / spec.intermediateSize) * 5.6;
    const architecturePosition: [number, number, number] = [layerX, Math.cos(angle) * ring, Math.sin(angle) * ring];

    const probeRank = probes.map((probe, probeIndex) => ({
      probe: probe.prompt,
      activation: z[neuron * probeCount + probeIndex],
      feature: probe.feature,
    })).sort((a, b) => Math.abs(b.activation) - Math.abs(a.activation)).slice(0, 5);

    neurons[neuron] = {
      index: neuron,
      layer,
      unit,
      label: `${bestSpec.label} ${direction}`,
      cluster: clustered.assignments[neuron],
      confidence: Math.min(1, magnitude / 2.5) * (0.35 + 0.65 * specificity),
      importance,
      specificity,
      causalScore: causal,
      position: [px, py, pz],
      architecturePosition,
      profile,
      topFeatures: ranked.slice(0, 4),
      topProbes: probeRank,
    };
  }

  const clusters: ClusterRecord[] = [];
  for (let cluster = 0; cluster < clusterCount; cluster++) {
    const members = neurons.filter((neuron) => neuron.cluster === cluster);
    if (!members.length) continue;
    const meanProfile = new Float32Array(featureCount);
    const center: [number, number, number] = [0, 0, 0];
    for (const member of members) {
      center[0] += member.position[0] / members.length;
      center[1] += member.position[1] / members.length;
      center[2] += member.position[2] / members.length;
      for (let f = 0; f < featureCount; f++) meanProfile[f] += member.profile[f] / members.length;
    }
    const ranked = FEATURES.map((feature, index) => ({ feature: feature.id, score: meanProfile[index] }))
      .sort((a, b) => Math.abs(b.score) - Math.abs(a.score));
    const dominant = featureById(ranked[0].feature);
    const second = featureById(ranked[1].feature);
    clusters.push({
      id: cluster,
      label: `${dominant.label}${second && Math.abs(ranked[1].score) > Math.abs(ranked[0].score) * 0.55 ? ` / ${second.label}` : ''}`,
      size: members.length,
      hue: dominant.hue,
      center,
      topFeatures: ranked.slice(0, 4),
    });
  }

  return {
    model: spec,
    neurons,
    clusters,
    features: FEATURES,
    probeCount,
    elapsedMs,
    backend,
    warnings,
  };
}

async function analyze(input: WorkerInMessage) {
  const started = performance.now();
  const warnings: string[] = [];
  const uploaded = input.type === 'analyze-files' ? input.files : null;
  const repoId = input.type === 'analyze-repo' ? input.repoId : 'uploaded/model';
  progress('inspect', 'Reading model card and configuration', 0.02);

  const [config, weightsResult] = await Promise.all([
    uploaded ? readUploadedConfig(uploaded) : readRepoConfig(repoId),
    uploaded ? loadUploadedWeights(uploaded) : loadRepoWeights(repoId, (detail) => progress('weights', detail, 0.12)),
  ]);

  const spec = modelSpecFromConfig(config, weightsResult.parameterCount, repoId);
  if (spec.parameterCount > 110_000_000) {
    warnings.push(`${(spec.parameterCount / 1e6).toFixed(1)}M parameters is above the 100M target; analysis may exceed browser memory.`);
  }
  progress('weights', `Arranging ${(spec.parameterCount / 1e6).toFixed(1)}M parameters`, 0.24);
  const runtimeWeights = arrangeWeights(spec, weightsResult.tensors);

  progress('tokenizer', 'Loading tokenizer locally', 0.31);
  const tokenizer = await loadTokenizer(uploaded, repoId);

  progress('engine', 'Starting WebGPU inference engine', 0.38);
  let engine: Engine;
  try {
    engine = await WebGpuTransformerEngine.create(spec, runtimeWeights) as Engine;
  } catch (error) {
    warnings.push(`WebGPU unavailable (${error instanceof Error ? error.message : String(error)}); using the much slower CPU fallback.`);
    engine = new CpuTransformerEngine(spec, runtimeWeights) as Engine;
  }

  const probes = PROBES.slice(0, input.probeLimit ?? PROBES.length);
  const maxSequence = Math.min(input.maxSequence ?? 64, 64, spec.maxSequence);
  const neuronCount = spec.layerCount * spec.intermediateSize;
  const activationMatrix = new Float32Array(neuronCount * probes.length);
  const probeMatrix = new Float32Array(probes.length);

  for (const [probeIndex, probe] of probes.entries()) {
    progress('probe', `Running probe ${probeIndex + 1}/${probes.length}: ${featureById(probe.feature).label}`, 0.42 + 0.46 * (probeIndex / probes.length));
    const tokens = encodePrompt(tokenizer, probe.prompt, maxSequence);
    if (!tokens.length) throw new Error(`Tokenizer produced no tokens for probe ${probe.id}`);
    const result = await engine.forward(tokens);
    if (result.activations.length !== neuronCount) {
      throw new Error(`Engine returned ${result.activations.length} activations, expected ${neuronCount}`);
    }
    for (let neuron = 0; neuron < neuronCount; neuron++) {
      activationMatrix[neuron * probes.length + probeIndex] = result.activations[neuron];
    }
    probeMatrix[probeIndex] = tokens.length;
  }

  progress('analyze', 'Scoring, clustering, and embedding neuron effects', 0.91);
  await new Promise((resolve) => setTimeout(resolve, 0));
  const result = analyzeActivations(
    activationMatrix,
    probeMatrix,
    probes,
    spec,
    runtimeWeights,
    performance.now() - started,
    engine.backend,
    warnings,
  );
  progress('done', 'Analysis complete', 1);
  post({ type: 'result', result });
}

self.onmessage = (event: MessageEvent<WorkerInMessage>) => {
  analyze(event.data).catch((error) => {
    post({ type: 'error', error: error instanceof Error ? error.message : String(error) });
  });
};
