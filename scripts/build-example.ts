// Rebuilds the atlas the app opens with. Needed whenever src/probes.ts or src/corpus.ts changes.
// Usage: npm run build:example -- <folder with distilgpt2 config, tokenizer and model.safetensors>
import { openAsBlob } from 'node:fs';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { analyzeModel, corpusGuesses, measureEffect } from '../src/ml/analyzeModel';
import { openUpload } from '../src/ml/checkpoint';
import { CpuEngine } from '../src/ml/cpuEngine';
import { Explainer } from '../src/ml/effects';
import { MAX_TOKENS } from '../src/ml/engine';
import { loadWeights, modelSpecFromConfig } from '../src/ml/model';
import { encodeNotes, encodeSnapshot } from '../src/ml/snapshot';
import { openTokenizer } from '../src/ml/tokenizer';

const folder = process.argv[2];
if (!folder) throw new Error('Pass the path of a distilgpt2 model folder');
const names = await readdir(folder);
const read = async (name: string) => (names.includes(name) ? readFile(join(folder, name), 'utf8') : undefined);

const files = await Promise.all(names.map(async (path) => ({ path, file: new File([await openAsBlob(join(folder, path))], path) })));
const checkpoint = await openUpload(files);
const spec = modelSpecFromConfig(JSON.parse((await read('config.json'))!) as Record<string, unknown>, checkpoint.parameterCount, 'distilgpt2');
const [weights, codec] = await Promise.all([loadWeights(spec, checkpoint), openTokenizer(read)]);
const explainer = new Explainer(spec, weights, async () => (
  weights.tied ? weights.embeddings : (await checkpoint.fetch([weights.unembedding])).get(weights.unembedding)!
), codec.text);
const lab = { spec, weights, engine: new CpuEngine(spec, weights), codec, explainer, maxTokens: MAX_TOKENS };
const atlas = await analyzeModel(lab);
for (const group of atlas.groups) if (group.family !== 'unclear') group.effect = await measureEffect(lab, atlas, { group: group.id });
atlas.guesses = await corpusGuesses(lab);
await writeFile('public/example-atlas.bin', encodeSnapshot(atlas));
console.log(`public/example-atlas.bin: ${atlas.neuronCount} neurons in ${atlas.groups.length} groups`);

await writeFile('public/example-notes.bin', encodeNotes(await explainer.explain([...atlas.group.keys()])));
console.log('public/example-notes.bin: what each neuron writes and connects to');
