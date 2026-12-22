import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { openUpload, toFloat32 } from '../src/ml/checkpoint';
import { CpuEngine } from '../src/ml/cpuEngine';
import { Explainer, measureContributions } from '../src/ml/effects';
import { runSentences } from '../src/ml/engine';
import { loadWeights, modelSpecFromConfig } from '../src/ml/model';
import { openTokenizer } from '../src/ml/tokenizer';
import { traceSentence } from '../src/ml/trace';
import { config, safetensors, shapes, type Dtype, type Family } from './helpers';

const FAMILIES: Family[] = ['gpt2', 'gpt_neox', 'gpt_neo', 'opt', 'llama'];
const near = (a: ArrayLike<number>, b: ArrayLike<number>, limit: number, what: string) => {
  assert.equal(a.length, b.length, what);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) <= limit, `${what} at ${i}: ${a[i]} and ${b[i]}`);
};

async function open(type: Family, dtype: Dtype = 'F32') {
  const checkpoint = await openUpload([{ path: 'model.safetensors', file: safetensors('model.safetensors', shapes(type), dtype) }]);
  const spec = modelSpecFromConfig(config(type), checkpoint.parameterCount, type);
  const weights = await loadWeights(spec, checkpoint);
  return { checkpoint, spec, weights, engine: new CpuEngine(spec, weights) };
}

// Same answers as PyTorch. The reference comes from scripts/make-reference.py, using these exact weights.
const reference = JSON.parse(await readFile('tests/reference.json', 'utf8')) as Record<Family, number[]>;
for (const type of FAMILIES) {
  const { spec, weights, engine } = await open(type);
  const { activations } = await runSentences(spec, weights, engine, [[3, 7, 1, 12, 5]]);
  near(activations, reference[type], 2e-5, `${type} against PyTorch`);
}

for (const type of FAMILIES) {
  const { spec, weights, engine } = await open(type);
  const sentences = [[3, 7, 1, 12, 5], [9], [2, 2, 8]];
  const neurons = spec.layerCount * spec.intermediateSize;
  const together = await runSentences(spec, weights, engine, sentences);
  for (const [i, ids] of sentences.entries()) {
    // Packing sentences into one batch must not let them see each other.
    const alone = await runSentences(spec, weights, engine, [ids]);
    near(together.activations.subarray(i * neurons, (i + 1) * neurons), alone.activations, 1e-5, `${type} batch`);
  }
  // Every token at once must equal reading each prefix on its own.
  const all = await runSentences(spec, weights, engine, [sentences[0]], { everyToken: true });
  // Holding neurons at the values they already have changes nothing. Silencing them does.
  const frozen = new Uint8Array(all.activations.length / sentences[0].length).fill(1);
  const last = all.activations.slice(-frozen.length);
  const one = await runSentences(spec, weights, engine, [sentences[0].slice(0, 1)], {});
  const same = await runSentences(spec, weights, engine, [sentences[0].slice(0, 1)], { silence: { mask: frozen, value: one.activations } });
  assert.deepEqual(same.hidden, one.hidden);
  const muted = await runSentences(spec, weights, engine, [sentences[0]], { silence: { mask: frozen, value: new Float32Array(frozen.length) } });
  assert.ok(last.some(Boolean) && muted.hidden.some((value, i) => Math.abs(value - all.hidden[all.hidden.length - muted.hidden.length + i]) > 1e-4));
  for (let t = 0; t < 5; t++) {
    const prefix = await runSentences(spec, weights, engine, [sentences[0].slice(0, t + 1)]);
    near(all.activations.subarray(t * neurons, (t + 1) * neurons), prefix.activations, 1e-5, `${type} prefix ${t}`);
  }
  // Half-precision files hold the same numbers here, so they must give the same result.
  for (const dtype of ['F16', 'BF16'] as const) {
    const half = await open(type, dtype);
    near((await runSentences(half.spec, half.weights, half.engine, sentences)).activations, together.activations, 0, `${type} ${dtype}`);
  }
}

// Shares are exact: neurons + attention + the words themselves add up to the whole difference.
{
  const { spec, weights, engine } = await open('gpt2');
  const { activations, hidden } = await runSentences(spec, weights, engine, [[3, 7, 1], [3, 7, 2]]);
  const { contributions } = measureContributions(spec, weights, [{ concept: 0, withConcept: 0, without: 1 }], 1, activations, hidden);
  const neurons = spec.layerCount * spec.intermediateSize;
  const difference = hidden.slice(0, 8).map((value, d) => value - hidden[8 + d]);
  const scale = weights.finalNorm.weight.map((g) => g * g);
  const total = difference.reduce((sum, value, d) => sum + scale[d] * value * value, 0);
  let expected = 0;
  weights.layers.forEach((layer, l) => {
    const down = toFloat32({ dtype: 'F32', shape: [16 * 8], bytes: layer.down.bytes });
    for (let n = 0; n < 16; n++) {
      const change = activations[l * 16 + n] - activations[neurons + l * 16 + n];
      for (let d = 0; d < 8; d++) expected += (change * down[n * 8 + d] * scale[d] * difference[d]) / total;
    }
  });
  assert.ok(Math.abs(contributions.reduce((a, b) => a + b, 0) - expected) < 1e-4);
}

// A trace explains the guess exactly: every part's push adds up to the score, and each head's to its layer's attention.
for (const type of FAMILIES) {
  const { spec, weights } = await open(type);
  const explainer = new Explainer(spec, weights, async () => weights.embeddings, (id) => `w${id}`);
  const ids = [3, 7, 1, 12, 5];
  const lab = { spec, weights, engine: new CpuEngine(spec, weights), explainer, maxTokens: 8, codec: { encode: () => ({ ids, lead: 0 }), text: (id: number) => `w${id}` } };
  const plain = { group: new Uint8Array(spec.layerCount * spec.intermediateSize), baseline: { rest: new Float32Array(spec.layerCount * spec.intermediateSize) } };
  const trace = await traceSentence(lab as never, plain as never, 'anything');
  near(trace.activations.subarray(4 * spec.layerCount * spec.intermediateSize), reference[type], 2e-5, `${type} traced`);
  const { layerCount: L, headCount: H } = spec;
  const { hidden } = await runSentences(spec, weights, lab.engine, [ids], { everyToken: true });
  near(trace.stream.subarray(L * 5 * spec.hiddenSize), hidden, 1e-6, `${type} stream`);
  for (let t = 0; t < 5; t++) {
    let sum = trace.startPush[t];
    for (let l = 0; l < L; l++) {
      sum += trace.attentionPush[t * L + l] + trace.neuronsPush[t * L + l];
      if (!weights.layers[l].attentionOut.bias) {
        const heads = trace.headPush.subarray((t * L + l) * H, (t * L + l + 1) * H).reduce((a, b) => a + b, 0);
        assert.ok(Math.abs(heads - trace.attentionPush[t * L + l]) < 1e-4, `${type} heads`);
      }
    }
    assert.ok(Math.abs(sum - trace.score[t]) < 1e-4, `${type}: ${sum} is not ${trace.score[t]}`);
  }
  for (let row = 0; row < L * H * 5; row++) {
    const read = trace.attention.subarray(row * 5, row * 5 + 5);
    assert.ok(Math.abs(read.reduce((a, b) => a + b, 0) - 255) <= 3 && read.subarray((row % 5) + 1).every((value) => !value));
  }
  const guesses = await new Promise<string[]>((done) => {
    const words: string[] = [];
    explainer.guess(hidden, (_, chances) => { words.push(explainer.top(chances, 1)[0].word); }).then(() => done(words));
  });
  assert.deepEqual(trace.guesses.map((list) => list.at(-1)![0].word), guesses);
}

// Links run forwards only, are ordered by strength, and agree from both ends.
for (const type of ['gpt2', 'llama'] as const) {
  const { spec, weights } = await open(type);
  const explainer = new Explainer(spec, weights, async () => weights.embeddings, (id) => `w${id}`);
  const all = await explainer.explain([...Array(32).keys()], 16);
  assert.deepEqual(all[3].fedBy, []);
  assert.deepEqual(all[20].feeds, []);
  assert.ok(all[3].feeds.every((link) => link.neuron >= 16) && all[3].feeds.length === 16);
  assert.ok(all[3].feeds.every((link, i, list) => !i || Math.abs(link.weight) <= Math.abs(list[i - 1].weight)));
  const forwards = all[3].feeds.find((link) => link.neuron === 20)!;
  assert.ok(Math.abs(forwards.weight - all[20].fedBy.find((link) => link.neuron === 3)!.weight) < 1e-6);
}

// PyTorch's own formats, current and pre-2020, hold the same model as the safetensors file.
for (const name of ['new', 'old']) {
  const file = new File([await readFile(`tests/fixtures/${name}.bin`)], 'pytorch_model.bin');
  const checkpoint = await openUpload([{ path: 'pytorch_model.bin', file }]);
  const spec = modelSpecFromConfig(config('opt'), checkpoint.parameterCount, 'opt');
  const weights = await loadWeights(spec, checkpoint);
  const { activations } = await runSentences(spec, weights, new CpuEngine(spec, weights), [[3, 7, 1, 12, 5]]);
  near(activations, reference.opt, 2e-5, `${name} PyTorch file`);
}

// Which files make up a model.
{
  const one = (name: string, key: string) => ({ path: name, file: safetensors(name.split('/').pop()!, { [key]: [2, 2] }) });
  const files = async (list: Array<{ path: string; file: File }>) => (await openUpload(list)).files;
  assert.deepEqual(await files([one('model.safetensors', 'w'), one('model.fp16.safetensors', 'w')]), ['model.safetensors']);
  const shard = 'model-00001-of-00001.safetensors';
  const index = { path: 'up/model.safetensors.index.json', file: new File([JSON.stringify({ weight_map: { w: `shards/${shard}` } })], 'i.json') };
  assert.deepEqual(await files([index, one(`up/${shard}`, 'w'), one(`up/shards/${shard}`, 'w')]), [`shards/${shard}`]);
  await assert.rejects(files([one('weights-00001-of-00002.safetensors', 'a'), one('weights-00002-of-00002.safetensors', 'b')]), /refusing to merge unrelated checkpoints/);
  const pair = ['model-00001-of-00002.fp16.safetensors', 'model-00002-of-00002.fp16.safetensors'];
  assert.deepEqual(await files([one('model-00001-of-00002.safetensors', 'x'), one(pair[0], 'a'), one(pair[1], 'b')]), pair);
  const current = ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'];
  assert.deepEqual(await files([one('model-00001-of-00003.safetensors', 'x'), one(current[0], 'a'), one(current[1], 'b')]), current);
  await assert.rejects(files([one('model-00001-of-00003.safetensors', 'x')].concat(one('model-00002-of-00003.safetensors', 'y'))), /Some shards are missing/);
}

// Clear refusals instead of wrong answers.
{
  const refuse = (extra: Record<string, unknown>, reason: RegExp) => assert.throws(() => modelSpecFromConfig({ ...config('llama'), ...extra }, 1, 'x'), reason);
  refuse({ model_type: 'mamba' }, /aren’t supported yet/);
  refuse({ hidden_act: 'mystery' }, /activation/);
  refuse({ rope_scaling: { rope_type: 'llama3' } }, /position encoding/);
}

// A tokenizer built from vocab.json and merges.txt, with a leading token the reader never sees.
{
  const vocab = { '</s>': 0, h: 1, i: 2, hi: 3, 'Ġ': 4, 'Ġhi': 5 };
  const parts: Record<string, string> = {
    'vocab.json': JSON.stringify(vocab),
    'merges.txt': '#version: 0.2\nh i\nĠ hi\n',
    'tokenizer_config.json': JSON.stringify({ bos_token: '</s>', add_bos_token: true, tokenizer_class: 'GPT2Tokenizer' }),
  };
  const codec = await openTokenizer(async (name) => parts[name]);
  assert.deepEqual(codec.encode('hi hi', 10), { ids: [0, 3, 5], lead: 1 });
  assert.deepEqual([3, 5].map(codec.text), ['hi', ' hi']);
  await assert.rejects(openTokenizer(async () => undefined), /no tokenizer/);
}

console.log('engine tests passed');
