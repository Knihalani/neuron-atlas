import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { PATTERNS, SHORT, TEXTS, tokenViews } from '../src/corpus';
import { findTriggers, hottest, makeGroups, probePairs, TOPS } from '../src/ml/analyze';
import { decodeNotes, decodeSnapshot, encodeNotes, encodeSnapshot } from '../src/ml/snapshot';
import { FEATURES, PROBES } from '../src/probes';
import { frame, project, projectionMatrix, viewMatrix, type Vec3 } from '../src/space/camera';
import { layOut } from '../src/space/layout';
import { MAX_GROUPS } from '../src/space/renderer';
import { hashToPlace, neuronName, parseNeuron, placeToHash, storedReading, topTokens } from '../src/store';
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
  assert.ok(PATTERNS.length < MAX_GROUPS);
  Object.keys(SHORT).forEach((id) => assert.ok(PATTERNS.some((pattern) => pattern.id === id), id));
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
  assert.equal(atlas.guesses!.length, atlas.tokens.length);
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
  assert.deepEqual(again.guesses, atlas.guesses);
  assert.deepEqual(again.groups.map((group) => group.effect), atlas.groups.map((group) => group.effect));
  again.groups.forEach((group, g) => group.heat.forEach((value, t) => assert.ok(Math.abs(value - atlas.groups[g].heat[t]) < 1e-5)));
}

// Reading a stored sentence lights the right group at the right word.
{
  const reading = storedReading(atlas, TEXTS.findIndex((text) => text.startsWith('Add 3 cups')));
  const numbers = atlas.groups.findIndex((group) => group.pattern === 'number');
  const at = reading.tokens.indexOf(' 150');
  assert.ok(reading.levels[numbers][at] > 0.6);
  assert.ok(reading.levels[numbers][reading.tokens.indexOf(' cups')] < 0.3);
  assert.equal(reading.guesses.length, reading.tokens.length);
}

// Places survive the trip through the URL, use only plain characters, and nonsense is ignored.
{
  const neuron = 3 * size + 1182;
  assert.equal(neuronName(atlas, neuron), 'L3.1182');
  for (const text of ['3.1182', 'L3.1182', 'l3 1182', 'layer 3 neuron 1182', '3/1182', 'l3-1182']) assert.equal(parseNeuron(atlas, text), neuron, text);
  for (const text of ['9.1', '0.99999', 'code', '']) assert.equal(parseNeuron(atlas, text), null, text);
  const nowhere = { group: null, neuron: null, trait: null };
  for (const place of [{ ...nowhere, group: atlas.group[neuron], neuron }, { ...nowhere, group: 2 }, { ...nowhere, trait: 4 }, nowhere]) {
    const hash = placeToHash(atlas, place);
    assert.match(hash, /^(#[a-z0-9-]+)?$/);
    assert.deepEqual(hashToPlace(atlas, hash), place);
  }
  for (const hash of ['#nope', '#l99-1', '#trait-nope', '#%']) assert.deepEqual(hashToPlace(atlas, hash), nowhere);
  assert.ok(topTokens(atlas, neuron).every((t) => t < atlas.tokens.length));
}

// 3D: clusters keep apart, balls stay inside their radius, and opened beads do not touch.
{
  const space = layOut(atlas);
  const dust = atlas.groups.length - 1;
  for (let i = 0; i < dust; i++) {
    for (let j = i + 1; j < dust; j++) {
      const gap = Math.hypot(...[0, 1, 2].map((a) => space.centers[i * 3 + a] - space.centers[j * 3 + a]));
      assert.ok(gap > space.radius[i] + space.radius[j], `${atlas.groups[i].label} touches ${atlas.groups[j].label}`);
    }
    for (const n of space.members[i]) assert.ok(Math.hypot(...space.ball.subarray(n * 3, n * 3 + 3)) <= space.radius[i]);
  }
  const some = space.members[4];
  for (let a = 0; a < some.length; a++) {
    for (let b = a + 1; b < some.length; b++) {
      const far = Math.hypot(...[0, 1, 2].map((k) => space.disc[some[a] * 3 + k] - space.disc[some[b] * 3 + k]));
      assert.ok(far > 1.7 * space.bead, `${some[a]} touches ${some[b]}`);
    }
  }
  // Layers run left to right.
  assert.ok(space.layerX[4].every((x, l, all) => !l || x > all[l - 1]));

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
