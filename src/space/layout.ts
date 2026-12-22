import type { Atlas } from '../types';

export const DISC = 5;
/** Shared by the shader's pillar heights and by picking. */
export const TALL = 6;

export interface SpaceLayout {
  /** Each neuron's place on its slide. The same group is in the same place on every slide. */
  y: Float32Array;
  z: Float32Array;
  layer: Uint16Array;
  /** Radius of one pillar. */
  radius: number;
  /** Tallest a pillar can grow, set so it never reaches the next slide. */
  tall: number;
  /** Resting position of each slide along the model's axis. */
  slides: Float32Array;
  islands: Array<{ y: number; z: number; radius: number }>;
}

export const pillarHeight = (value: number, tall: number) => tall * (0.03 + 0.97 * Math.min(1, Math.abs(value) / TALL) ** 0.9);

/** Two directions that spread the groups' profiles out most, so groups with alike effects start as neighbours. */
function spread(profiles: Float32Array[]): Array<[number, number]> {
  const width = profiles[0].length;
  const rows = profiles.map((row) => {
    const length = Math.hypot(...row) || 1;
    return row.map((value) => value / length);
  });
  const axes: Float32Array[] = [];
  for (let a = 0; a < 2; a++) {
    let axis = Float32Array.from({ length: width }, (_, i) => Math.sin(i * 7.3 + a * 2 + 1));
    for (let round = 0; round < 60; round++) {
      const next = new Float32Array(width);
      for (const row of rows) {
        const dot = row.reduce((sum, value, i) => sum + value * axis[i], 0);
        for (let i = 0; i < width; i++) next[i] += dot * row[i];
      }
      for (const other of axes) {
        const dot = next.reduce((sum, value, i) => sum + value * other[i], 0);
        for (let i = 0; i < width; i++) next[i] -= dot * other[i];
      }
      const length = Math.hypot(...next) || 1;
      axis = next.map((value) => value / length);
    }
    axes.push(axis);
  }
  return rows.map((row) => axes.map((axis) => row.reduce((sum, value, i) => sum + value * axis[i], 0)) as [number, number]);
}

export function spaceLayout(atlas: Atlas): SpaceLayout {
  const { layerCount, intermediateSize } = atlas.model;
  const cells = atlas.clusters.map(() => Array.from({ length: layerCount }, () => [] as number[]));
  for (let n = 0; n < atlas.neuronCount; n++) cells[atlas.cluster[n]][Math.floor(n / intermediateSize)].push(n);

  // Sizes are in units of one pillar's spacing until everything is scaled onto the disc.
  const a = 1 / Math.sqrt(Math.PI);
  const radii = cells.map((layers) => a * Math.sqrt(Math.max(...layers.map((cell) => cell.length))) + 1.4);
  const reach = Math.sqrt(radii.reduce((sum, r) => sum + r * r, 0));
  const places = spread(atlas.clusters.map((item) => item.profile)).map(([y, z], i) => ({
    y: (y + Math.sin(i * 12.9) * 0.02) * reach * 1.2, z: (z + Math.cos(i * 7.7) * 0.02) * reach * 1.2,
  }));
  for (let round = 0; round < 900; round++) {
    // Pull inwards, then push overlapping islands apart. The pull fades so the last rounds only separate.
    const pull = 0.03 * Math.max(0, 1 - round / 700);
    for (const place of places) {
      place.y *= 1 - pull;
      place.z *= 1 - pull;
    }
    for (let i = 0; i < places.length; i++) {
      for (let j = i + 1; j < places.length; j++) {
        const dy = places[j].y - places[i].y;
        const dz = places[j].z - places[i].z;
        const apart = Math.hypot(dy, dz) || 1e-3;
        const push = (radii[i] + radii[j] - apart) / 2;
        if (push <= 0) continue;
        places[i].y -= (dy / apart) * push; places[i].z -= (dz / apart) * push;
        places[j].y += (dy / apart) * push; places[j].z += (dz / apart) * push;
      }
    }
  }
  const middle = { y: 0, z: 0 };
  let outer = 0;
  for (let round = 0; round < 200; round++) {
    // Walk the centre towards whichever island sticks out furthest: the smallest circle around them all.
    let far = 0;
    outer = 0;
    places.forEach((place, i) => {
      const distance = Math.hypot(place.y - middle.y, place.z - middle.z) + radii[i];
      if (distance > outer) { outer = distance; far = i; }
    });
    middle.y += (places[far].y - middle.y) / (round + 2);
    middle.z += (places[far].z - middle.z) / (round + 2);
  }
  outer = Math.max(...places.map((place, i) => Math.hypot(place.y - middle.y, place.z - middle.z) + radii[i]));
  const scale = (DISC * 0.965) / outer;
  const islands = places.map((place, i) => ({ y: (place.y - middle.y) * scale, z: (place.z - middle.z) * scale, radius: radii[i] * scale }));

  const y = new Float32Array(atlas.neuronCount);
  const z = new Float32Array(atlas.neuronCount);
  const layer = new Uint16Array(atlas.neuronCount);
  cells.forEach((layers, k) => layers.forEach((cell, l) => {
    // Strongest in the middle, spiralling out, so every group reads as a hill.
    cell.sort((m, n) => Math.abs(atlas.score[n]) - Math.abs(atlas.score[m]) || m - n);
    cell.forEach((n, i) => {
      const r = a * Math.sqrt(i + 0.3) * scale;
      const angle = i * 2.399963;
      y[n] = islands[k].y + r * Math.sin(angle);
      z[n] = islands[k].z + r * Math.cos(angle);
      layer[n] = l;
    });
  }));

  const gap = Math.max(1.15, Math.min(4.2, 25 / Math.max(1, layerCount - 1)));
  return {
    y, z, layer, islands,
    radius: scale * 0.43,
    tall: Math.min(gap * 0.62, 1.7),
    slides: Float32Array.from({ length: layerCount }, (_, l) => (l - (layerCount - 1) / 2) * gap),
  };
}

/** Moves the other slides out of the way of the one being read. */
export function partSlides(layout: SpaceLayout, open: number | null): Float32Array {
  if (open === null) return layout.slides;
  return layout.slides.map((x, l) => x + Math.sign(l - open) * 5);
}
