import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { PATTERNS, TEXTS, tokenViews } from '../src/corpus';
import { findTriggers, hottest, makeGroups, probePairs, TOPS } from '../src/ml/analyze';
import { decodeNotes, decodeSnapshot, decodeTraces, encodeNotes, encodeSnapshot, encodeTraces } from '../src/ml/snapshot';
import { FEATURES, PROBES } from '../src/probes';
import { frame, project, projectionMatrix, viewMatrix, type Vec3 } from '../src/space/camera';
import { cell, layOut, tile, under } from '../src/space/layout';
import { hashToPlace, neuronName, parseNeuron, placeToHash, topTokens } from '../src/store';
import type { ModelSpec } from '../src/types';

// Every trait is tested by the same number of complete pairs.
{
  const pairs = probePairs(PROBES);
  assert.equal(pairs.length * 2, PROBES.length);
  FEATURES.forEach((feature, c) => assert.equal(pairs.filter((pair) => pair.concept === c).length, 2, feature.id));
}

// Words are put back together from tokens, and the plain-language tests judge them in context.
{
  const seen = (text: string, tokens: string[], id: string) => {
    const test = PATTERNS.find((pattern) => pattern.id === id)!.test;
    return tokenViews(text, tokens).flatMap((view, i) => (test(view) ? [tokens[i]] : []));
  };
  const text = 'The dog barked at Maria, and 12 cats ran.';
  const tokens = ['The', ' dog', ' bark', 'ed', ' at', ' Maria', ',', ' and', ' 12', ' cats', ' ran', '.'];
  assert.deepEqual(seen(text, tokens, 'past'), ['ed', ' ran']);
  assert.deepEqual(seen(text, tokens, 'people'), [' Maria']);
  assert.deepEqual(seen(text, tokens, 'number'), [' 12']);
  assert.deepEqual(seen(text, tokens, 'plural'), [' cats']);
  assert.deepEqual(seen(text, tokens, 'noun'), [' dog']);
  assert.deepEqual(seen(text, tokens, 'fragment'), ['ed']);
  assert.deepEqual(seen(text, tokens, 'comma'), [',']);
  assert.deepEqual(seen(text, tokens, 'stop'), ['.']);
  assert.equal(new Set(PATTERNS.map((pattern) => pattern.id)).size, PATTERNS.length);
}

const load = async (path: string) => {
  const bytes = await readFile(path);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
};
const atlas = decodeSnapshot(await load('public/example-atlas.bin'));
const size = atlas.model.intermediateSize;

// A neuron built to follow a trigger is filed under it. Noise is not, and neither is one that fires on half the evidence.
{
  const spec = { layerCount: 1, intermediateSize: 90, gated: false } as ModelSpec;
  const views = TEXTS.flatMap((text, s) => tokenViews(text, atlas.tokens.filter((token) => token.sentence === s).map((token) => token.text)));
  const number = PATTERNS.findIndex((pattern) => pattern.id === 'number');
  const activations = new Float32Array(atlas.tokens.length * 90);
  let seed = 1;
  const noise = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  views.forEach((view, t) => {
    const on = PATTERNS[number].test(view);
    for (let n = 0; n < 90; n++) {
      const follows = n < 30 ? on : n < 60 ? on && atlas.tokens[t].sentence % 4 < 2 : false;
      activations[t * 90 + n] = noise() * 0.5 + (follows ? 2 : 0) - 0.1;
    }
  });
  const { best, match, baseline, tops } = findTriggers(spec, TEXTS, atlas.tokens, activations);
  assert.ok(best.slice(0, 30).every((p) => p === number));
  // The other half is noise, which slips past the half-by-half check about once in a hundred.
  assert.ok(best.slice(30, 60).filter((p) => p >= 0).length <= 2);
  assert.ok(best.slice(60).every((p) => p < 0));
  best.fill(-1, 30);
  const { groups, group } = makeGroups(spec, atlas.tokens.length, best, match, baseline, activations);
  assert.deepEqual(groups.map((item) => [item.pattern, item.size]), [['number', 30], ['unclear', 60]]);
  assert.equal(group[5], 0);
  for (const t of hottest(atlas, groups[0].heat, 5)) assert.match(atlas.tokens[t].text, /\d/);
  const where = [...tops.subarray(0, TOPS)].map((t) => atlas.tokens[t].sentence);
  assert.equal(new Set(where).size, TOPS);
}

// The shipped example is complete, self-consistent and survives a round trip.
{
  assert.equal(atlas.neuronCount, 18432);
  assert.equal(atlas.groups.reduce((sum, group) => sum + group.size, 0), atlas.neuronCount);
  assert.equal(atlas.groups.at(-1)!.family, 'unclear');
  for (const group of atlas.groups) {
    assert.equal(group.size, atlas.group.reduce((sum, g) => sum + Number(g === group.id), 0));
    assert.equal(group.layers.reduce((a, b) => a + b, 0), group.size);
    if (group.family === 'unclear') continue;
    // Switching a group off must matter more than switching off random neurons, or its page would be claiming too much.
    assert.ok(group.effect!.shift > group.effect!.control * 2, group.label);
    assert.ok(group.effect!.cases.length > 3 && group.effect!.helps.length > 2);
  }
  const again = decodeSnapshot(encodeSnapshot(atlas).buffer as ArrayBuffer);
  assert.deepEqual(again.group, atlas.group);
  assert.deepEqual(again.tops, atlas.tops);
  assert.deepEqual(again.groups.map((group) => group.effect), atlas.groups.map((group) => group.effect));
  again.groups.forEach((group, g) => group.heat.forEach((value, t) => assert.ok(Math.abs(value - atlas.groups[g].heat[t]) < 1e-5)));
}

// The bundled runs are whole, add up, and survive a round trip.
{
  const traces = decodeTraces(await load('public/example-traces.bin'));
  assert.ok(traces.length > 4);
  const { layerCount: L, hiddenSize, headCount } = atlas.model;
  for (const trace of traces) {
    const T = trace.tokens.length;
    assert.equal(trace.activations.length, T * atlas.neuronCount);
    assert.equal(trace.stream.length, (L + 1) * T * hiddenSize);
    assert.equal(trace.attention.length, L * headCount * T * T);
    for (let t = 0; t < T; t++) {
      let sum = trace.startPush[t];
      for (let l = 0; l < L; l++) sum += trace.attentionPush[t * L + l] + trace.neuronsPush[t * L + l];
      assert.ok(Math.abs(sum - trace.score[t]) < 1e-3, `${trace.text} at ${t}`);
    }
  }
  const [again] = decodeTraces(encodeTraces([traces[0]]).buffer as ArrayBuffer);
  assert.deepEqual(again.movers, traces[0].movers);
  assert.deepEqual(again.attention, traces[0].attention);
  assert.deepEqual(again.guesses, traces[0].guesses);
  again.activations.forEach((value, i) => assert.ok(Math.abs(value - traces[0].activations[i]) < 1e-3));
}

// Places survive the trip through the URL, use only plain characters, and nonsense is ignored.
{
  const neuron = 3 * size + 1182;
  assert.equal(neuronName(atlas, neuron), 'L3.1182');
  for (const text of ['3.1182', 'L3.1182', 'l3 1182', 'layer 3 neuron 1182', '3/1182', 'l3-1182']) assert.equal(parseNeuron(atlas, text), neuron, text);
  for (const text of ['9.1', '0.99999', 'code', '']) assert.equal(parseNeuron(atlas, text), null, text);
  const nowhere = { group: null, neuron: null, trait: null, head: null, layer: null };
  for (const place of [{ ...nowhere, neuron }, { ...nowhere, head: 27 }, { ...nowhere, layer: 5 }, { ...nowhere, group: 2 }, { ...nowhere, trait: 4 }, nowhere]) {
    const hash = placeToHash(atlas, place);
    assert.match(hash, /^(#[a-z0-9-]+)?$/);
    assert.deepEqual(hashToPlace(atlas, hash), place);
  }
  for (const hash of ['#nope', '#l99-1', '#l2-h12', '#layer-6', '#trait-nope', '#%']) assert.deepEqual(hashToPlace(atlas, hash), nowhere);
  assert.ok(topTokens(atlas, neuron).every((t) => t < atlas.tokens.length));
}

// 3D: every neuron, head and stream number has its own place, and pointing there finds it again.
for (const model of [atlas.model, { layerCount: 30, headCount: 9, hiddenSize: 576, intermediateSize: 1536 }, { layerCount: 1, headCount: 1, hiddenSize: 7, intermediateSize: 13 }]) {
  const space = layOut(model as ModelSpec);
  const last = model.layerCount;
  for (let n = 0; n < model.intermediateSize; n++) assert.deepEqual(under(space, last, ...cell(space, space.neurons, n)), { neuron: (last - 1) * model.intermediateSize + n });
  for (let d = 0; d < model.hiddenSize; d++) assert.deepEqual(under(space, 0, ...cell(space, space.stream, d)), { stream: 0 });
  for (let h = 0; h < model.headCount; h++) {
    const [x, z] = tile(space, h);
    assert.deepEqual(under(space, 1, x + space.attention.tile / 2, z + space.attention.tile / 2), { head: h });
  }
  assert.equal(under(space, 1, space.right + 1, 0), null);
}

// The camera fits what it is asked to show into the free part of the screen.
{
  const balls = [[-9, -5, -5], [-9, 5, 5], [9, -5, 5], [9, 5, -5], [2, 1, 9]].map((at) => ({ at: at as Vec3, radius: 1 }));
  for (const [width, height, insets] of [[1200, 700, { left: 10, right: 380, top: 70, bottom: 90 }], [390, 800, { left: 10, right: 10, top: 60, bottom: 420 }]] as const) {
    const pose = frame(-0.6, 0.3, balls, width, height, insets);
    const view = viewMatrix(pose);
    const projection = projectionMatrix(width, height, insets, pose.distance);
    const seen = balls.map(({ at }) => project(view, projection, at, width, height));
    assert.ok(seen.every(([x, y]) => x > insets.left && x < width - insets.right && y > insets.top && y < height - insets.bottom), `${width}`);
    // Tight: the subject nearly fills the free area on at least one axis.
    const span = (k: 0 | 1) => Math.max(...seen.map((p) => p[k])) - Math.min(...seen.map((p) => p[k]));
    assert.ok(span(0) > 0.6 * (width - insets.left - insets.right) || span(1) > 0.6 * (height - insets.top - insets.bottom));
  }
}

// Bundled explanations cover every neuron and survive the trip.
{
  const look = decodeNotes(await load('public/example-notes.bin'));
  for (const n of [0, 3 * size + 1182, atlas.neuronCount - 1]) {
    const note = look(n);
    assert.equal(note.promotes.length, 6);
    assert.equal(note.fedBy.length, n < size ? 0 : 6);
    assert.equal(note.feeds.length, n >= 5 * size ? 0 : 6);
  }
  const some = [look(0), look(5000)];
  const again = decodeNotes(encodeNotes(some).buffer as ArrayBuffer);
  assert.deepEqual([again(0), again(1)], some);
}

console.log('atlas tests passed');
