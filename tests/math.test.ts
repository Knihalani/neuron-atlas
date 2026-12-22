import assert from 'node:assert/strict';
import { CpuTransformerEngine, layerNormRows } from '../src/ml/cpuEngine';
import { jacobiEigen, kmeans, projectPca, zScoreMatrix } from '../src/ml/analysisMath';
import { arrangeWeights, modelSpecFromConfig } from '../src/ml/model';
import { loadUploadedWeights } from '../src/ml/safetensors';
import type { TensorData } from '../src/types';

function tensor(shape: number[], scale = 0.03): TensorData {
  const count = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) data[i] = Math.sin(i * 12.9898) * scale;
  return { shape, data };
}

function bias(count: number): TensorData {
  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) data[i] = Math.cos(i * 4.7) * 0.01;
  return { shape: [count], data };
}

function safetensorsFile(name: string, tensorName: string, value: number): File {
  const header = new TextEncoder().encode(JSON.stringify({
    [tensorName]: { dtype: 'F32', shape: [1], data_offsets: [0, 4] },
  }));
  const buffer = new ArrayBuffer(8 + header.length + 4);
  const view = new DataView(buffer);
  view.setBigUint64(0, BigInt(header.length), true);
  new Uint8Array(buffer, 8, header.length).set(header);
  view.setFloat32(8 + header.length, value, true);
  return new File([buffer], name);
}

function syntheticGpt2() {
  const dim = 8;
  const inter = 16;
  const layers = 2;
  const vocab = 24;
  const positions = 16;
  const tensors = new Map<string, TensorData>();
  tensors.set('wte.weight', tensor([vocab, dim], 0.08));
  tensors.set('wpe.weight', tensor([positions, dim], 0.02));
  tensors.set('ln_f.weight', { shape: [dim], data: new Float32Array(dim).fill(1) });
  tensors.set('ln_f.bias', bias(dim));
  for (let layer = 0; layer < layers; layer++) {
    const base = `h.${layer}`;
    tensors.set(`${base}.ln_1.weight`, { shape: [dim], data: new Float32Array(dim).fill(1) });
    tensors.set(`${base}.ln_1.bias`, bias(dim));
    tensors.set(`${base}.ln_2.weight`, { shape: [dim], data: new Float32Array(dim).fill(1) });
    tensors.set(`${base}.ln_2.bias`, bias(dim));
    tensors.set(`${base}.attn.c_attn.weight`, tensor([dim, dim * 3]));
    tensors.set(`${base}.attn.c_attn.bias`, bias(dim * 3));
    tensors.set(`${base}.attn.c_proj.weight`, tensor([dim, dim]));
    tensors.set(`${base}.attn.c_proj.bias`, bias(dim));
    tensors.set(`${base}.mlp.c_fc.weight`, tensor([dim, inter]));
    tensors.set(`${base}.mlp.c_fc.bias`, bias(inter));
    tensors.set(`${base}.mlp.c_proj.weight`, tensor([inter, dim]));
    tensors.set(`${base}.mlp.c_proj.bias`, bias(dim));
  }
  return tensors;
}

{
  const input = Float32Array.from([1, 2, 3, 4, 2, 3, 4, 5]);
  const output = new Float32Array(8);
  layerNormRows(input, new Float32Array(4).fill(1), new Float32Array(4), 2, 4, 1e-5, output);
  for (let row = 0; row < 2; row++) {
    const mean = output.slice(row * 4, row * 4 + 4).reduce((a, b) => a + b, 0) / 4;
    assert.ok(Math.abs(mean) < 1e-5);
  }
}

{
  const matrix = Float32Array.from([
    10, 0, 0.2,
    9.8, 0.1, 0,
    -10, 0, -0.1,
    -9.7, 0.2, 0,
  ]);
  const result = kmeans(matrix, 4, 3, 2, 20);
  assert.equal(result.assignments[0], result.assignments[1]);
  assert.equal(result.assignments[2], result.assignments[3]);
  assert.notEqual(result.assignments[0], result.assignments[2]);
}

{
  const covariance = Float32Array.from([2, 0, 0, 0, 1, 0, 0, 0, 0.5]);
  const eigen = jacobiEigen(covariance, 3, 20);
  assert.ok(Math.abs(eigen.values[0] - 2) < 1e-4);
  const projected = projectPca(Float32Array.from([1, 0, 0, 0, 1, 0, 2, 0, 0]), 3, 3, 3);
  assert.equal(projected.length, 9);
  assert.ok([...projected].every(Number.isFinite));
}

{
  const z = zScoreMatrix(Float32Array.from([1, 2, 3, 10, 20, 30]), 2, 3);
  assert.ok([...z].every(Number.isFinite));
  assert.ok(z[2] > z[0]);
}

{
  const config = {
    model_type: 'gpt2',
    n_embd: 8,
    n_layer: 2,
    n_head: 2,
    n_inner: 16,
    vocab_size: 24,
    n_positions: 16,
  };
  const tensors = syntheticGpt2();
  const spec = modelSpecFromConfig(config, 1000, 'synthetic');
  const weights = arrangeWeights(spec, tensors);
  const engine = new CpuTransformerEngine(spec, weights);
  const output = engine.forward([1, 2, 3]);
  assert.equal(output.activations.length, 32);
  assert.ok([...output.activations].every(Number.isFinite));
}

{
  const result = await loadUploadedWeights([
    { path: 'model.safetensors', file: safetensorsFile('model.safetensors', 'w', 1) },
    { path: 'model.fp16.safetensors', file: safetensorsFile('model.fp16.safetensors', 'w', 2) },
  ]);
  assert.deepEqual(result.files, ['model.safetensors']);
  assert.equal(result.tensors.get('w')?.data[0], 1);
}

{
  const shardName = 'model-00001-of-00001.safetensors';
  const index = new File([JSON.stringify({ weight_map: { w: `shards/${shardName}` } })], 'model.safetensors.index.json');
  const result = await loadUploadedWeights([
    { path: 'upload/model.safetensors.index.json', file: index },
    { path: `upload/${shardName}`, file: safetensorsFile(shardName, 'w', 3) },
    { path: `upload/shards/${shardName}`, file: safetensorsFile(shardName, 'w', 4) },
  ]);
  assert.deepEqual(result.files, [`shards/${shardName}`]);
  assert.equal(result.tensors.get('w')?.data[0], 4);
}

{
  const first = 'weights-00001-of-00002.safetensors';
  const second = 'weights-00002-of-00002.safetensors';
  await assert.rejects(
    loadUploadedWeights([
      { path: first, file: safetensorsFile(first, 'w1', 5) },
      { path: second, file: safetensorsFile(second, 'w2', 6) },
    ]),
    /refusing to merge unrelated checkpoints/,
  );
}

{
  const incomplete = 'model-00001-of-00002.safetensors';
  const fp16a = 'model-00001-of-00002.fp16.safetensors';
  const fp16b = 'model-00002-of-00002.fp16.safetensors';
  const result = await loadUploadedWeights([
    { path: incomplete, file: safetensorsFile(incomplete, 'ignored', 0) },
    { path: fp16a, file: safetensorsFile(fp16a, 'w1', 7) },
    { path: fp16b, file: safetensorsFile(fp16b, 'w2', 8) },
  ]);
  assert.deepEqual(result.files, [fp16a, fp16b]);
  assert.equal(result.tensors.get('w1')?.data[0], 7);
  assert.equal(result.tensors.get('w2')?.data[0], 8);
}

{
  const oldShard = 'model-00001-of-00003.safetensors';
  const currentA = 'model-00001-of-00002.safetensors';
  const currentB = 'model-00002-of-00002.safetensors';
  const result = await loadUploadedWeights([
    { path: oldShard, file: safetensorsFile(oldShard, 'ignored', 0) },
    { path: currentA, file: safetensorsFile(currentA, 'w1', 9) },
    { path: currentB, file: safetensorsFile(currentB, 'w2', 10) },
  ]);
  assert.deepEqual(result.files, [currentA, currentB]);
  assert.equal(result.tensors.get('w1')?.data[0], 9);
  assert.equal(result.tensors.get('w2')?.data[0], 10);
}

console.log('math and inference tests passed');
