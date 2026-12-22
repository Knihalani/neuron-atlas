// Rebuilds the atlas the app opens with. Needed whenever src/probes.ts changes.
// Usage: npm run build:example -- <folder with distilgpt2 config, tokenizer and model.safetensors>
import { mkdir, writeFile } from 'node:fs/promises';
import { encodeSnapshot } from '../src/ml/snapshot';
import { analyzeFolder } from './node-model';

const folder = process.argv[2];
if (!folder) throw new Error('Pass the path of a distilgpt2 model folder');
const { atlas } = await analyzeFolder(folder, 'distilgpt2');
await mkdir('public', { recursive: true });
await writeFile('public/example.atlas', encodeSnapshot(atlas));
console.log(`public/example.atlas: ${atlas.neuronCount} neurons, ${atlas.probes.length} probe sentences`);
