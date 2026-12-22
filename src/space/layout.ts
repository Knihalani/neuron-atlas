import type { ModelSpec } from '../types';

/**
 * The model drawn to scale: one cell is one number. The stream after each layer
 * is a plate in the middle, with that layer's attention heads on its left and
 * its neurons on its right. Slot 0 is the word going in; layer l is slot l + 1.
 */
export interface Layout {
  layers: number;
  heads: number;
  inter: number;
  dim: number;
  /** Height between slots. */
  gap: number;
  /** Angle the whole stack is first seen from. */
  pitch: number;
  depth: number;
  neurons: Plate;
  stream: Plate;
  attention: { x: number; columns: number; rows: number; tile: number; step: number; width: number };
  left: number;
  right: number;
}

export interface Plate { x: number; columns: number; rows: number }

export type Spot = { neuron: number } | { head: number } | { stream: number };

const BETWEEN = 12;

export function layOut(spec: ModelSpec): Layout {
  const { intermediateSize: inter, hiddenSize: dim, headCount: heads, layerCount: layers } = spec;
  const columns = Math.max(8, Math.round(Math.sqrt(inter * 3) / 8) * 8);
  const rows = Math.ceil(inter / columns);
  const streamColumns = Math.ceil(dim / rows);
  const headRows = Math.max(1, Math.round(Math.sqrt(heads / 1.4)));
  const headColumns = Math.ceil(heads / headRows);
  const space = rows * 0.04;
  const tile = (rows - space * (headRows - 1)) / headRows;
  const step = tile + space;
  const width = headColumns * step - space;
  // Deep models are stacked tighter, and looked at from lower down, to keep the cells large.
  const deep = layers > 14;
  const total = width + BETWEEN + streamColumns + BETWEEN + columns;
  const left = -total / 2;
  return {
    layers, heads, inter, dim, gap: rows * (deep ? 0.5 : 0.92), pitch: deep ? 0.27 : 0.5, depth: rows, left, right: total / 2,
    attention: { x: left, columns: headColumns, rows: headRows, tile, step, width },
    stream: { x: left + width + BETWEEN, columns: streamColumns, rows: Math.ceil(dim / streamColumns) },
    neurons: { x: left + width + BETWEEN * 2 + streamColumns, columns, rows },
  };
}

/** Centre of a cell on the ground plane. Index 0 is at the back left, then row by row. */
export function cell(layout: Layout, plate: Plate, index: number): [number, number] {
  return [plate.x + (index % plate.columns) + 0.5, Math.floor(index / plate.columns) + 0.5 - layout.depth / 2];
}

/** Corner of a head's tile nearest the back left. */
export function tile({ attention, depth }: Layout, head: number): [number, number] {
  return [attention.x + (head % attention.columns) * attention.step, Math.floor(head / attention.columns) * attention.step - depth / 2];
}

/** What lies under a point on a slot's plane. */
export function under(layout: Layout, slot: number, x: number, z: number): Spot | null {
  const deep = z + layout.depth / 2;
  if (deep < 0 || deep >= layout.depth) return null;
  const index = (plate: Plate, count: number) => {
    const column = Math.floor(x - plate.x);
    const found = Math.floor(deep) * plate.columns + column;
    return column >= 0 && column < plate.columns && found < count ? found : null;
  };
  if (index(layout.stream, layout.dim) !== null) return { stream: slot };
  if (!slot) return null;
  const neuron = index(layout.neurons, layout.inter);
  if (neuron !== null) return { neuron: (slot - 1) * layout.inter + neuron };
  const { attention: a } = layout;
  const column = Math.floor((x - a.x) / a.step);
  const row = Math.floor(deep / a.step);
  const head = row * a.columns + column;
  return column >= 0 && column < a.columns && head < layout.heads ? { head: (slot - 1) * layout.heads + head } : null;
}
