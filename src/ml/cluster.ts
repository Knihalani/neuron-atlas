import type { ClusterRecord, FeatureSpec } from '../types';

function randomFrom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

/**
 * Groups neurons whose responses to all concepts have the same shape, however
 * strong. (k-means on unit-length profiles, seeded so results repeat exactly.)
 */
export function clusterProfiles(scores: Float32Array, neurons: number, width: number, iterations = 24): { assignment: Uint8Array; count: number } {
  const unit = new Float32Array(scores.length);
  const active: number[] = [];
  for (let n = 0; n < neurons; n++) {
    let square = 0;
    for (let c = 0; c < width; c++) square += scores[n * width + c] ** 2;
    if (!square) continue;
    active.push(n);
    for (let c = 0; c < width; c++) unit[n * width + c] = scores[n * width + c] / Math.sqrt(square);
  }
  const wanted = Math.min(active.length, 24, Math.max(8, Math.round(Math.sqrt(active.length) / 6)));
  // Neurons that never changed have no profile to compare, so they form the last group by themselves.
  const assignment = new Uint8Array(neurons).fill(wanted);
  if (!wanted) return { assignment, count: 1 };
  const closeness = (n: number, centres: Float32Array, k: number) => {
    let dot = 0;
    for (let c = 0; c < width; c++) dot += unit[n * width + c] * centres[k * width + c];
    return dot;
  };

  const random = randomFrom(20);
  const centres = new Float32Array(wanted * width);
  const distance = new Float32Array(neurons).fill(Infinity);
  let pick = active[Math.floor(random() * active.length)];
  for (let k = 0; k < wanted; k++) {
    centres.set(unit.subarray(pick * width, (pick + 1) * width), k * width);
    let total = 0;
    for (const n of active) {
      distance[n] = Math.min(distance[n], Math.max(0, 1 - closeness(n, centres, k)));
      total += distance[n];
    }
    let left = random() * total;
    pick = active.find((n) => (left -= distance[n]) <= 0) ?? active[active.length - 1];
  }

  for (let round = 0; round < iterations; round++) {
    let moved = 0;
    const sums = new Float32Array(centres.length);
    for (const n of active) {
      let best = 0;
      let high = -Infinity;
      for (let k = 0; k < wanted; k++) {
        const value = closeness(n, centres, k);
        if (value > high) { high = value; best = k; }
      }
      if (assignment[n] !== best) moved++;
      assignment[n] = best;
      for (let c = 0; c < width; c++) sums[best * width + c] += unit[n * width + c];
    }
    for (let k = 0; k < wanted; k++) {
      let square = 0;
      for (let c = 0; c < width; c++) square += sums[k * width + c] ** 2;
      if (square) for (let c = 0; c < width; c++) centres[k * width + c] = sums[k * width + c] / Math.sqrt(square);
    }
    if (moved < neurons / 1000) break;
  }
  return { assignment, count: wanted + 1 };
}

/** Names each group by what it does, and drops empty ones. Rewrites `assignment` to match, largest group first. */
export function describeClusters(assignment: Uint8Array, count: number, scores: Float32Array, concepts: FeatureSpec[]): ClusterRecord[] {
  const width = concepts.length;
  const sizes = new Uint32Array(count);
  const means = new Float32Array(count * width);
  assignment.forEach((k, n) => {
    sizes[k]++;
    for (let c = 0; c < width; c++) means[k * width + c] += scores[n * width + c];
  });
  const silent = (k: number) => means.subarray(k * width, (k + 1) * width).every((value) => value === 0);
  const order = [...sizes.keys()].filter((k) => sizes[k]).sort((a, b) => Number(silent(a)) - Number(silent(b)) || sizes[b] - sizes[a]);
  const renumber = new Uint8Array(count);
  order.forEach((k, i) => { renumber[k] = i; });
  assignment.forEach((k, n) => { assignment[n] = renumber[k]; });

  const used = new Set<string>();
  return order.map((k, id) => {
    if (silent(k)) return { id, label: 'Never fired', size: sizes[k], profile: new Float32Array(width), silent: true };
    const profile = means.slice(k * width, (k + 1) * width).map((value) => value / sizes[k]);
    const ranked = [...profile.keys()].sort((a, b) => Math.abs(profile[b]) - Math.abs(profile[a]));
    const say = (c: number) => `${concepts[c].label} ${profile[c] >= 0 ? 'up' : 'down'}`;
    const strong = ranked.filter((c, i) => i === 0 || (i < 2 && Math.abs(profile[c]) > 0.6 * Math.abs(profile[ranked[0]])));
    let parts = strong.length;
    let label = '';
    do {
      label = ranked.slice(0, parts).map((c, i) => (i ? say(c).toLowerCase() : say(c))).join(', ');
    } while (used.has(label) && ++parts <= width);
    used.add(label);
    return { id, label, size: sizes[k], profile, silent: false };
  });
}
