import type { Family } from '../corpus';
import type { Atlas } from '../types';

/**
 * Where every bead sits. Closed, a group is a ball, with early layers at its
 * core. Open, the same beads form one disc per layer, first layer on the left.
 */
export interface Layout {
  /** Radius of one bead. */
  bead: number;
  /** groups × 3. */
  centers: Float32Array;
  radius: Float32Array;
  /** neurons × 3, relative to the group's centre. */
  ball: Float32Array;
  disc: Float32Array;
  /** Per group: half its length when open, its widest disc, and where each layer's disc stands. */
  half: Float32Array;
  wide: Float32Array;
  layerX: Float32Array[];
  layerWide: Float32Array[];
  members: Uint32Array[];
}

const BEAD = 0.1;
const TURN = Math.PI * (3 - Math.sqrt(5));

/** Where each kind of trigger gathers, Similar kinds sit side by side. */
const HOME: Record<Exclude<Family, 'unclear'>, [number, number, number]> = {
  symbols: [-5.2, 1.7, 0], numbers: [-4.4, -2.2, 0.6], grammar: [0, 1.5, -0.4], words: [0.6, -2.3, 0.4], names: [5, -1.7, 0], mood: [5, 1.9, 0.3],
};

export function layOut(atlas: Atlas): Layout {
  const { groups, neuronCount, model } = atlas;
  const size = model.intermediateSize;
  const members = groups.map((group) => new Uint32Array(group.size));
  const filled = new Uint32Array(groups.length);
  for (let n = 0; n < neuronCount; n++) members[atlas.group[n]][filled[atlas.group[n]]++] = n;

  const radius = Float32Array.from(groups, (group) => BEAD * 1.32 * Math.cbrt(group.size) + BEAD);
  const centers = new Float32Array(groups.length * 3);
  const clear = groups.filter((group) => group.family !== 'unclear');
  clear.forEach(({ id, family }, i) => {
    const home = HOME[family as keyof typeof HOME];
    const angle = i * TURN;
    const out = 0.4 + 0.09 * i;
    centers.set([home[0] + out * Math.cos(angle), home[1] + out * Math.sin(angle), home[2] + 1.1 * Math.sin(angle * 3)], id * 3);
  });
  // Pull each group home and push overlapping ones apart until they settle, with room for a name above each.
  for (let round = 0; round < 400; round++) {
    for (const { id, family } of clear) {
      const home = HOME[family as keyof typeof HOME];
      for (let a = 0; a < 3; a++) centers[id * 3 + a] += (home[a] - centers[id * 3 + a]) * 0.02 * Math.max(0, 1 - round / 250);
    }
    for (const { id: i } of clear) {
      for (const { id: j } of clear) {
        if (j <= i) continue;
        // Only across and up: from the front, nothing may hide behind something else.
        const d = [0, 1].map((a) => centers[j * 3 + a] - centers[i * 3 + a]);
        const far = Math.hypot(d[0], d[1]) || 1e-3;
        const push = (radius[i] + radius[j] + 0.12 - far) / far / 2;
        if (push <= 0) continue;
        for (let a = 0; a < 2; a++) {
          centers[i * 3 + a] -= d[a] * push;
          centers[j * 3 + a] += d[a] * push;
        }
      }
    }
  }

  let reach = 1;
  for (const { id } of clear) reach = Math.max(reach, Math.hypot(centers[id * 3], centers[id * 3 + 1], centers[id * 3 + 2]) + radius[id]);

  const ball = new Float32Array(neuronCount * 3);
  const disc = new Float32Array(neuronCount * 3);
  const half = new Float32Array(groups.length);
  const wide = new Float32Array(groups.length);
  const layerX: Float32Array[] = [];
  const layerWide: Float32Array[] = [];
  groups.forEach((group, g) => {
    const mine = members[g];
    mine.forEach((n, i) => {
      // Even spread over directions, and over volume from the core outwards.
      const y = 1 - 2 * ((i * 0.7548776662 + 0.5) % 1);
      const around = 2 * Math.PI * ((i * 0.569840291) % 1);
      const ring = Math.sqrt(Math.max(0, 1 - y * y));
      const share = (i + 0.5) / mine.length;
      // Unexplained neurons drift around everything else as dust.
      const out = group.family === 'unclear' ? reach * (1.15 + 0.75 * ((i * 0.3819660113) % 1)) : (radius[g] - BEAD) * Math.cbrt(share);
      ball.set([out * ring * Math.cos(around), out * y, out * ring * Math.sin(around)], n * 3);
    });
    const step = BEAD * 1.22;
    const widths = Float32Array.from(group.layers, (count) => (count ? step * Math.sqrt(count) + BEAD : 0));
    wide[g] = Math.max(...widths);
    const gap = Math.max(BEAD * 7, wide[g] * 1.15);
    const xs = Float32Array.from(group.layers, (_, l) => (l - (model.layerCount - 1) / 2) * gap);
    half[g] = ((model.layerCount - 1) / 2) * gap + BEAD;
    layerX.push(xs);
    layerWide.push(widths);
    for (let l = 0, at = 0; l < model.layerCount; l++) {
      const here = mine.slice(at, at + group.layers[l]);
      at += group.layers[l];
      // The neurons that follow the trigger most closely stand in the middle.
      here.sort((a, b) => atlas.match[b] - atlas.match[a] || atlas.outputRank[b] - atlas.outputRank[a]);
      here.forEach((n, i) => {
        const out = step * Math.sqrt(i + 0.5);
        disc.set([xs[l], out * Math.sin(i * TURN), out * Math.cos(i * TURN)], n * 3);
      });
    }
  });
  if (size * model.layerCount !== neuronCount) throw new Error('The atlas is incomplete');
  return { bead: BEAD, centers, radius, ball, disc, half, wide, layerX, layerWide, members };
}
