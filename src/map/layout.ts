import type { Atlas } from '../types';

export interface Row {
  concept: number;
  y: number;
  height: number;
}

export interface MapLayout {
  /** Centre of every square, in CSS pixels. */
  x: Float32Array;
  y: Float32Array;
  /** Side of the squares, 0 for a neuron this view leaves out. */
  size: number;
  shown: Uint8Array;
  /** One entry per concept: where its label sits. */
  rows: Row[];
  /** Left edge and width of each layer column. */
  columns: Array<{ x: number; width: number }>;
  /** Score gridlines, only in the single-concept view. */
  ticks: Array<{ y: number; value: number }>;
  height: number;
}

const COLUMN_GAP = 14;
const ROW_GAP = 9;

/** Concepts with the most neurons first. Fixed per model, so rows never trade places while reading. */
export function conceptOrder(atlas: Atlas): number[] {
  const counts = new Uint32Array(atlas.concepts.length);
  for (const concept of atlas.concept) counts[concept]++;
  return atlas.concepts.map((_, i) => i).sort((a, b) => counts[b] - counts[a] || a - b);
}

function columnsFor(layers: number, left: number, width: number) {
  const gap = Math.min(COLUMN_GAP, (width / layers) * 0.14);
  const each = (width - gap * (layers - 1)) / layers;
  return Array.from({ length: layers }, (_, layer) => ({ x: left + layer * (each + gap), width: each }));
}

/** Rows are concepts, columns are layers, and each block is sorted by `values`, highest at the left. */
export function overviewLayout(atlas: Atlas, order: number[], values: Float32Array, box: { left: number; width: number; height: number; minRow: number }): MapLayout {
  const { layerCount, intermediateSize } = atlas.model;
  const columns = columnsFor(layerCount, box.left, box.width);
  const cells: number[][][] = atlas.concepts.map(() => Array.from({ length: layerCount }, () => []));
  for (let n = 0; n < atlas.neuronCount; n++) cells[atlas.concept[n]][Math.floor(n / intermediateSize)].push(n);
  const largest = cells.map((row) => Math.max(...row.map((cell) => cell.length)));

  // The biggest square size at which every block still fits.
  const room = box.height - ROW_GAP * order.length;
  let pitch = 10;
  let perColumn: number[] = [];
  for (; pitch > 1; pitch -= 0.25) {
    const across = Math.max(1, Math.floor(columns[0].width / pitch));
    perColumn = largest.map((count) => Math.ceil(count / across));
    const total = perColumn.reduce((sum, count) => sum + Math.max(box.minRow, count * pitch), 0);
    if (total <= room) break;
  }

  const x = new Float32Array(atlas.neuronCount);
  const y = new Float32Array(atlas.neuronCount);
  const rows: Row[] = [];
  const used = perColumn.reduce((sum, count) => sum + Math.max(box.minRow, count * pitch), 0);
  const spare = Math.max(0, room - used) / order.length;
  let top = 0;
  for (const concept of order) {
    // Short rows have height to spare, so stack into a block rather than a hairline.
    const down = Math.max(1, perColumn[concept], Math.floor((box.minRow * 0.75) / pitch));
    const height = Math.max(box.minRow, down * pitch) + ROW_GAP + spare;
    rows.push({ concept, y: top, height });
    cells[concept].forEach((cell, layer) => {
      cell.sort((a, b) => values[b] - values[a] || a - b);
      cell.forEach((n, i) => {
        x[n] = columns[layer].x + (Math.floor(i / down) + 0.5) * pitch;
        y[n] = top + ROW_GAP / 2 + ((i % down) + 0.5) * pitch;
      });
    });
    top += height;
  }
  return { x, y, size: pitch - Math.max(0.6, pitch * 0.16), shown: new Uint8Array(atlas.neuronCount).fill(1), rows, columns, ticks: [], height: top };
}

/** One concept: still a column per layer, but height is now the neuron's score. */
export function conceptLayout(atlas: Atlas, order: number[], concept: number, rest: MapLayout, box: { left: number; width: number; height: number }): MapLayout {
  const { layerCount, intermediateSize } = atlas.model;
  const columns = columnsFor(layerCount, box.left + 34, box.width - 34);
  const members: number[] = [];
  let reach = 1;
  for (let n = 0; n < atlas.neuronCount; n++) {
    if (atlas.concept[n] !== concept) continue;
    members.push(n);
    reach = Math.max(reach, Math.abs(atlas.score[n]));
  }
  const margin = 26;
  const scale = (box.height / 2 - margin) / reach;
  const middle = box.height / 2;

  let pitch = 9;
  let bins = new Map<number, number[]>();
  for (; pitch > 1.5; pitch -= 0.25) {
    bins = new Map();
    let widest = 0;
    for (const n of members) {
      const layer = Math.floor(n / intermediateSize);
      const key = layer * 10000 + Math.round((atlas.score[n] * scale) / pitch) + 5000;
      const bin = bins.get(key);
      if (bin) bin.push(n);
      else bins.set(key, [n]);
      widest = Math.max(widest, bins.get(key)!.length);
    }
    if (widest * pitch <= columns[0].width) break;
  }

  // Neurons outside the concept keep their overview position and shrink to nothing there.
  const x = rest.x.slice();
  const y = rest.y.slice();
  const shown = new Uint8Array(atlas.neuronCount);
  for (const [key, bin] of bins) {
    const layer = Math.floor(key / 10000);
    const step = (key % 10000) - 5000;
    const centre = columns[layer].x + columns[layer].width / 2;
    bin.sort((a, b) => Math.abs(atlas.score[b]) - Math.abs(atlas.score[a]) || a - b);
    bin.forEach((n, i) => {
      x[n] = centre + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * pitch;
      y[n] = middle - step * pitch;
      shown[n] = 1;
    });
  }

  const ticks: MapLayout['ticks'] = [];
  const every = reach > 3 ? 2 : 1;
  for (let value = -Math.floor(reach / every) * every; value <= reach; value += every) ticks.push({ y: middle - value * scale, value });

  const rowHeight = Math.min(38, box.height / order.length);
  return {
    x, y, shown, columns, ticks,
    size: pitch - Math.max(0.6, pitch * 0.16),
    rows: order.map((item, i) => ({ concept: item, y: i * rowHeight, height: rowHeight })),
    height: box.height,
  };
}

/** Nearest visible square within `radius`, or null. */
export function pick(layout: MapLayout, px: number, py: number, radius: number): number | null {
  let best = radius * radius;
  let found: number | null = null;
  for (let n = 0; n < layout.x.length; n++) {
    if (!layout.shown[n]) continue;
    const distance = (layout.x[n] - px) ** 2 + (layout.y[n] - py) ** 2;
    if (distance < best) {
      best = distance;
      found = n;
    }
  }
  return found;
}

/** The next square in an arrow-key direction: close by, and mostly that way. */
export function step(layout: MapLayout, from: number, dx: number, dy: number): number {
  let best = Infinity;
  let found = from;
  for (let n = 0; n < layout.x.length; n++) {
    if (!layout.shown[n] || n === from) continue;
    const ax = layout.x[n] - layout.x[from];
    const ay = layout.y[n] - layout.y[from];
    const along = ax * dx + ay * dy;
    if (along < 0.5) continue;
    const across = Math.abs(ax * dy) + Math.abs(ay * dx);
    const cost = along + across * 3;
    if (cost < best) {
      best = cost;
      found = n;
    }
  }
  return found;
}
