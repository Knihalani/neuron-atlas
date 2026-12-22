import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { conceptLayout, conceptOrder, overviewLayout, pick, step } from '../src/map/layout';
import { buildAtlas, CLEAR_GAP, conceptReader, measureBaseline, probePairs, similarNeurons, toResponses } from '../src/ml/analyze';
import { CpuTransformerEngine } from '../src/ml/cpuEngine';
import { arrangeWeights, modelSpecFromConfig } from '../src/ml/model';
import { decodeSnapshot, encodeSnapshot } from '../src/ml/snapshot';
import { FEATURES, PROBES } from '../src/probes';
import { hashToPlace, neuronName, parseNeuron, placeToHash } from '../src/store';
import type { ModelSpec, TensorData } from '../src/types';

const wave = (shape: number[], scale = 0.05): TensorData => ({
  shape,
  data: Float32Array.from({ length: shape.reduce((a, b) => a * b, 1) }, (_, i) => Math.sin(i * 12.9898) * scale),
});

function tinyGpt2() {
  const spec = modelSpecFromConfig({ model_type: 'gpt2', n_embd: 8, n_layer: 2, n_head: 2, n_inner: 16, vocab_size: 24, n_positions: 16 }, 1000, 'tiny');
  const tensors = new Map<string, TensorData>([['wte.weight', wave([24, 8], 0.4)], ['wpe.weight', wave([16, 8])], ['ln_f.weight', wave([8], 1)], ['ln_f.bias', wave([8])]]);
  for (let layer = 0; layer < 2; layer++) {
    for (const norm of ['ln_1', 'ln_2']) {
      tensors.set(`h.${layer}.${norm}.weight`, { shape: [8], data: new Float32Array(8).fill(1) });
      tensors.set(`h.${layer}.${norm}.bias`, wave([8]));
    }
    tensors.set(`h.${layer}.attn.c_attn.weight`, wave([8, 24], 0.3)); tensors.set(`h.${layer}.attn.c_attn.bias`, wave([24]));
    tensors.set(`h.${layer}.attn.c_proj.weight`, wave([8, 8], 0.3)); tensors.set(`h.${layer}.attn.c_proj.bias`, wave([8]));
    tensors.set(`h.${layer}.mlp.c_fc.weight`, wave([8, 16], 0.3)); tensors.set(`h.${layer}.mlp.c_fc.bias`, wave([16]));
    tensors.set(`h.${layer}.mlp.c_proj.weight`, wave([16, 8], 0.3)); tensors.set(`h.${layer}.mlp.c_proj.bias`, wave([8]));
  }
  return new CpuTransformerEngine(spec, arrangeWeights(spec, tensors));
}

// Capturing every token in one pass must equal reading each prefix on its own.
{
  const engine = tinyGpt2();
  const ids = [3, 7, 1, 12, 5];
  const all = engine.forward(ids, true).tokenActivations!;
  assert.equal(all.length, ids.length * 32);
  ids.forEach((_, t) => {
    const prefix = engine.forward(ids.slice(0, t + 1)).activations;
    prefix.forEach((value, n) => assert.ok(Math.abs(value - all[t * 32 + n]) < 1e-5, `token ${t}, neuron ${n}`));
  });
  assert.equal(engine.forward(ids).tokenActivations, undefined);
}

// Every concept is tested by the same number of complete pairs, or the rows would not be comparable.
{
  const pairs = probePairs(PROBES);
  assert.equal(pairs.length * 2, PROBES.length);
  FEATURES.forEach((feature, c) => assert.equal(pairs.filter((pair) => pair.concept === c).length, 2, feature.id));
}

// A neuron built to fire on questions is filed under questions; one that only passes one pair is flagged.
{
  const model = { layerCount: 1, intermediateSize: 3, name: 'x' } as ModelSpec;
  const c = FEATURES.findIndex((feature) => feature.id === 'question');
  const [first, second] = probePairs(PROBES).filter((pair) => pair.concept === c);
  const raw = new Float32Array(3 * PROBES.length);
  raw[first.withConcept] = 1; raw[second.withConcept] = 1;
  raw[PROBES.length + first.withConcept] = 1;
  raw[2 * PROBES.length + first.without] = 1; raw[2 * PROBES.length + second.without] = 1;
  const baseline = measureBaseline(raw, 3, PROBES.length);
  const atlas = buildAtlas({ model, responses: toResponses(raw, 3, PROBES.length, baseline), norms: new Float32Array([1, 3, 2]), baseline, backend: 'cpu' });
  assert.deepEqual([...atlas.concept], [c, c, c]);
  assert.deepEqual([...atlas.consistent], [1, 0, 1]);
  assert.ok(atlas.score[0] > 0 && atlas.score[2] < 0);
  assert.deepEqual([...atlas.outputRank], [0, 1, 0.5]);
}

const file = await readFile('public/example.atlas');
const atlas = decodeSnapshot(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer);
const size = atlas.model.intermediateSize;

// The shipped example is complete, self-consistent and survives a round trip.
{
  assert.equal(atlas.neuronCount, 18432);
  assert.ok(atlas.responses.every(Number.isFinite));
  const again = decodeSnapshot(encodeSnapshot(atlas).buffer as ArrayBuffer);
  assert.deepEqual(again.concept, atlas.concept);
  assert.deepEqual(again.responses, atlas.responses);
  for (let n = 0; n < atlas.neuronCount; n += 97) {
    if (!atlas.consistent[n]) continue;
    for (const pair of atlas.pairs.filter((item) => item.concept === atlas.concept[n])) {
      const gap = atlas.responses[n * PROBES.length + pair.withConcept] - atlas.responses[n * PROBES.length + pair.without];
      assert.ok(gap * Math.sign(atlas.score[n]) >= CLEAR_GAP);
    }
  }
}

// Reading a probe sentence back should point at the concept it was written for.
{
  const read = conceptReader(atlas);
  const at = (p: number) => Float32Array.from({ length: atlas.neuronCount }, (_, n) => atlas.responses[n * PROBES.length + p]);
  for (const id of ['question', 'code', 'number']) {
    const c = FEATURES.findIndex((feature) => feature.id === id);
    const pair = atlas.pairs.find((item) => item.concept === c)!;
    const reading = read(at(pair.withConcept));
    assert.equal(reading.indexOf(Math.max(...reading)), c, id);
  }
}

// Overview: everyone is inside their own row and column, sorted, and nobody overlaps.
{
  const order = conceptOrder(atlas);
  const box = { left: 186, width: 860, height: 680, minRow: 20 };
  const map = overviewLayout(atlas, order, atlas.score, box);
  assert.ok(map.height <= box.height + 1);
  const seen = new Set<string>();
  for (let n = 0; n < atlas.neuronCount; n++) {
    const row = map.rows.find((item) => item.concept === atlas.concept[n])!;
    const column = map.columns[Math.floor(n / size)];
    assert.ok(map.y[n] > row.y && map.y[n] < row.y + row.height, `row of ${n}`);
    assert.ok(map.x[n] > column.x && map.x[n] < column.x + column.width, `column of ${n}`);
    seen.add(`${map.x[n].toFixed(2)},${map.y[n].toFixed(2)}`);
  }
  assert.equal(seen.size, atlas.neuronCount);
  assert.equal(pick(map, map.x[500], map.y[500], 9), 500);
  assert.equal(pick(map, -100, -100, 9), null);
  const right = step(map, 500, 1, 0);
  assert.ok(map.x[right] > map.x[500]);

  const c = order[3];
  const one = conceptLayout(atlas, order, c, map, { left: 186, width: 860, height: 680 });
  for (let n = 0; n < atlas.neuronCount; n++) {
    assert.equal(one.shown[n], atlas.concept[n] === c ? 1 : 0);
    if (!one.shown[n]) continue;
    assert.ok(one.y[n] >= 0 && one.y[n] <= 680);
    const column = one.columns[Math.floor(n / size)];
    assert.ok(one.x[n] >= column.x - one.size && one.x[n] <= column.x + column.width + one.size);
  }
}

// Places survive the trip through the URL, and nonsense is ignored.
{
  const neuron = 3 * size + 1182;
  assert.equal(neuronName(atlas, neuron), 'L3.1182');
  for (const text of ['3.1182', 'L3.1182', 'l3 1182', 'layer 3 neuron 1182', '3/1182']) assert.equal(parseNeuron(atlas, text), neuron, text);
  for (const text of ['9.1', '0.99999', 'code', '']) assert.equal(parseNeuron(atlas, text), null, text);
  const concept = atlas.concept[neuron];
  assert.deepEqual(hashToPlace(atlas, placeToHash(atlas, concept, neuron)), { concept, neuron });
  assert.deepEqual(hashToPlace(atlas, '#nope/L99.1'), { concept: null, neuron: null });
  const alike = similarNeurons(atlas, neuron);
  assert.equal(alike.length, 6);
  assert.ok(alike.every((item, i) => item.neuron !== neuron && (!i || item.similarity <= alike[i - 1].similarity)));
}

console.log('atlas tests passed');
