import { FEATURES, PROBES } from '../probes';
import type { Atlas, ModelSpec } from '../types';
import { buildAtlas, measureBaseline, probePairs, toResponses } from './analyze';
import { measureContributions } from './effects';
import { runSentences, type Engine } from './engine';
import type { Weights } from './model';
import type { TextCodec } from './tokenizer';

/** The whole analysis, from test sentences to a finished atlas. Shared by the browser worker and the example builder. */
export async function analyzeModel(
  spec: ModelSpec, weights: Weights, engine: Engine, codec: TextCodec, maxTokens: number,
  options: { warnings?: string[]; onProgress?: (fraction: number) => void } = {},
): Promise<Atlas> {
  const sentences = PROBES.map((probe) => codec.encode(probe.prompt, maxTokens).ids);
  if (sentences.some((ids) => !ids.length)) throw new Error('This model’s tokenizer could not read the test sentences');
  const neurons = spec.layerCount * spec.intermediateSize;
  const { activations, hidden } = await runSentences(spec, weights, engine, sentences, { onProgress: options.onProgress });
  if (!activations.every(Number.isFinite)) throw new Error('The model produced invalid numbers. Its weights may be damaged.');

  const byNeuron = new Float32Array(activations.length);
  for (let p = 0; p < PROBES.length; p++) for (let n = 0; n < neurons; n++) byNeuron[n * PROBES.length + p] = activations[p * neurons + n];
  const baseline = measureBaseline(byNeuron, neurons, PROBES.length);
  const { norms, contributions } = measureContributions(spec, weights, probePairs(PROBES), FEATURES.length, activations, hidden);
  return buildAtlas({
    model: spec, responses: toResponses(byNeuron, neurons, PROBES.length, baseline),
    norms, contributions, baseline, backend: engine.backend, warnings: options.warnings,
  });
}
