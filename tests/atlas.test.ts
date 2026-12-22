import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { conceptLayout, conceptOrder, overviewLayout, pick, step } from '../src/map/layout';
import { buildAtlas, CLEAR_GAP, conceptReader, measureBaseline, probePairs, similarNeurons, toResponses } from '../src/ml/analyze';
import { decodeNotes, decodeSnapshot, encodeNotes, encodeSnapshot } from '../src/ml/snapshot';
import { FEATURES, PROBES } from '../src/probes';
import { hashToPlace, neuronName, parseNeuron, placeToHash } from '../src/store';
import type { ModelSpec } from '../src/types';
import { DISC, partSlides, spaceLayout } from '../src/space/layout';
import { fit, project, viewProjection, type Vec3 } from '../src/space/camera';
import { clusterProfiles } from '../src/ml/cluster';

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
  const atlas = buildAtlas({ model, responses: toResponses(raw, 3, PROBES.length, baseline), norms: new Float32Array([1, 3, 2]), contributions: new Float32Array(48), baseline, backend: 'cpu' });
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
  assert.deepEqual(again.cluster, atlas.cluster);
  assert.deepEqual(again.clusters.map((item) => item.label), atlas.clusters.map((item) => item.label));
  again.contributions.forEach((value, i) => assert.ok(Math.abs(value - atlas.contributions[i]) < 1e-6));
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
  const nowhere = { concept: null, cluster: null, layer: null, neuron: null };
  for (const place of [{ concept: 4, neuron }, { cluster: 2, layer: 3 }, { layer: 0 }, { cluster: 0, layer: 3, neuron }]) {
    assert.deepEqual(hashToPlace(atlas, placeToHash(atlas, { ...nowhere, ...place })), { ...nowhere, ...place });
  }
  assert.deepEqual(hashToPlace(atlas, '#nope/L99.1/group-99/layer-9'), nowhere);
  const alike = similarNeurons(atlas, neuron);
  assert.equal(alike.length, 6);
  assert.ok(alike.every((item, i) => item.neuron !== neuron && (!i || item.similarity <= alike[i - 1].similarity)));
}

// Groups: alike neurons land together whatever their strength, opposite ones apart, silent ones by themselves.
{
  const count = 400;
  const scores = new Float32Array(count * 16);
  for (let n = 0; n < count; n++) {
    if (n % 5 === 4) continue;
    for (let c = 0; c < 16; c++) scores[n * 16 + c] = Math.sin(n * 7 + c) * 0.02;
    scores[n * 16 + Math.floor((n % 5) / 2)] = (n % 5) % 2 ? -(1 + n / 100) : 1 + n / 100;
  }
  const { assignment } = clusterProfiles(scores, count, 16);
  const kinds = Array.from({ length: 5 }, (_, k) => new Set([...assignment].filter((_, n) => n % 5 === k)));
  kinds.forEach((a, i) => kinds.slice(i + 1).forEach((b) => assert.ok([...a].every((k) => !b.has(k)))));
  assert.equal(kinds[4].size, 1);
  assert.deepEqual(clusterProfiles(scores, count, 16).assignment, assignment);
  assert.equal(atlas.clusters.reduce((sum, item) => sum + item.size, 0), atlas.neuronCount);
  assert.equal(new Set(atlas.clusters.map((item) => item.label)).size, atlas.clusters.length);
}

// 3D: everyone fits on the disc, inside their group's circle, without touching a neighbour.
{
  const space = spaceLayout(atlas);
  for (let l = 0; l < atlas.model.layerCount; l += 5) {
    for (let n = l * size; n < (l + 1) * size; n++) {
      assert.ok(Math.hypot(space.y[n], space.z[n]) + space.radius <= DISC);
      const island = space.islands[atlas.cluster[n]];
      assert.ok(Math.hypot(space.y[n] - island.y, space.z[n] - island.z) + space.radius <= island.radius);
      for (let m = n + 1; m < (l + 1) * size; m++) {
        assert.ok((space.y[n] - space.y[m]) ** 2 + (space.z[n] - space.z[m]) ** 2 > (1.7 * space.radius) ** 2, `${n} touches ${m}`);
      }
    }
  }
  assert.ok(space.tall < space.slides[1] - space.slides[0]);
  assert.equal(partSlides(space, 3)[3], space.slides[3]);

  const corners: Vec3[] = [[-9, -5, -5], [-9, 5, 5], [9, -5, 5], [9, 5, -5], [9, 5, 5]];
  for (const [width, height] of [[1200, 700], [390, 600]]) {
    const pose = fit(-0.9, 0.3, corners, width, height, { x: 20, y: 30 });
    const seen = corners.map((p) => project(viewProjection(pose, width / height), ...p, width, height)!);
    assert.ok(seen.every(([x, y]) => x >= 19 && x <= width - 19 && y >= 29 && y <= height - 29));
    // Tight: the points reach the margin on at least one axis.
    assert.ok(Math.min(...seen.map(([x]) => x)) < 21 || Math.min(...seen.map(([, y]) => y)) < 31);
    // The model reads left to right.
    assert.ok(seen[0][0] < seen[2][0]);
  }
}

// Bundled explanations cover every neuron and survive the trip.
{
  const bytes = await readFile('public/example.notes');
  const look = decodeNotes(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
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
