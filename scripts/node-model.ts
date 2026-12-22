import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import { buildAtlas, measureBaseline, outputNorms, toResponses } from '../src/ml/analyze';
import { CpuTransformerEngine } from '../src/ml/cpuEngine';
import { arrangeWeights, modelSpecFromConfig } from '../src/ml/model';
import { parseSafetensors } from '../src/ml/safetensors';
import { PROBES } from '../src/probes';
import type { TensorData } from '../src/types';

/** Runs the same analysis as the browser worker, on a model folder on disk. */
export async function analyzeFolder(folder: string, name: string) {
  const json = async (file: string) => JSON.parse(await readFile(join(folder, file), 'utf8'));
  const tensors = new Map<string, TensorData>();
  const bytes = await readFile(join(folder, 'model.safetensors'));
  await parseSafetensors(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer, tensors);
  let parameters = 0;
  for (const tensor of tensors.values()) parameters += tensor.data.length;
  const spec = modelSpecFromConfig(await json('config.json'), parameters, name);
  const weights = arrangeWeights(spec, tensors);
  const tokenizer = new PreTrainedTokenizer(await json('tokenizer.json'), await json('tokenizer_config.json'));
  const engine = new CpuTransformerEngine(spec, weights);
  const encode = (text: string) => tokenizer.encode(text, { add_special_tokens: false });

  const neurons = spec.layerCount * spec.intermediateSize;
  const activations = new Float32Array(neurons * PROBES.length);
  PROBES.forEach((probe, p) => {
    const out = engine.forward(encode(probe.prompt)).activations;
    for (let n = 0; n < neurons; n++) activations[n * PROBES.length + p] = out[n];
  });
  const baseline = measureBaseline(activations, neurons, PROBES.length);
  const atlas = buildAtlas({
    model: spec,
    responses: toResponses(activations, neurons, PROBES.length, baseline),
    norms: outputNorms(weights, spec),
    baseline,
    backend: 'example',
  });
  return { atlas, engine, encode, tokenizer };
}
