// Writes the tiny test models to disk so scripts/make-reference.py can run them in PyTorch.
import { mkdir, writeFile } from 'node:fs/promises';
import { config, safetensors, shapes, type Family } from '../tests/helpers';

const folder = process.argv[2];
if (!folder) throw new Error('Pass a folder to write to');
for (const type of ['gpt2', 'gpt_neox', 'gpt_neo', 'opt', 'llama'] as Family[]) {
  await mkdir(`${folder}/${type}`, { recursive: true });
  await writeFile(`${folder}/${type}/config.json`, JSON.stringify(config(type)));
  await writeFile(`${folder}/${type}/model.safetensors`, new Uint8Array(await safetensors('m', shapes(type)).arrayBuffer()));
}
