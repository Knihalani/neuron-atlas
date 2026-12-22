import { PROBES } from '../probes';
import type { Atlas, Explanation, ModelSpec } from '../types';
import { buildAtlas } from './analyze';

/**
 * A finished analysis small enough to ship with the app (about 1.7 MB for
 * distilgpt2). Responses are stored in 1/16 standard deviation steps, and
 * contributions in 1/127 of the largest one for their concept.
 *
 * Layout: u32 header length, JSON header padded to 4 bytes, then
 * norms / mean / sd as f32, then neurons × probes as i8, neurons × concepts
 * as i8, and each neuron's group as u8.
 */
const STEP = 16;

interface Header {
  model: ModelSpec;
  probeIds: string[];
  /** Largest contribution per concept, which is what 127 stands for. */
  shares: number[];
}

export function encodeSnapshot(atlas: Atlas): Uint8Array {
  const width = atlas.concepts.length;
  const shares = atlas.concepts.map((_, c) => {
    let most = 0;
    for (let n = 0; n < atlas.neuronCount; n++) most = Math.max(most, Math.abs(atlas.contributions[n * width + c]));
    return most || 1;
  });
  const header: Header = { model: atlas.model, probeIds: atlas.probes.map((probe) => probe.id), shares };
  let text = JSON.stringify(header);
  while (new TextEncoder().encode(text).length % 4) text += ' ';
  const head = new TextEncoder().encode(text);
  const n = atlas.neuronCount;
  const out = new Uint8Array(4 + head.length + n * 13 + atlas.responses.length + atlas.contributions.length);
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  let offset = 4 + head.length;
  for (const values of [atlas.norms, atlas.baseline.mean, atlas.baseline.sd]) {
    out.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), offset);
    offset += values.byteLength;
  }
  const packed = new Int8Array(out.buffer, offset);
  atlas.responses.forEach((value, i) => { packed[i] = Math.max(-127, Math.min(127, Math.round(value * STEP))); });
  offset += atlas.responses.length;
  const shared = new Int8Array(out.buffer, offset);
  atlas.contributions.forEach((value, i) => { shared[i] = Math.round((value / shares[i % width]) * 127); });
  out.set(atlas.cluster, offset + atlas.contributions.length);
  return out;
}

export function decodeSnapshot(buffer: ArrayBuffer): Atlas {
  const headLength = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headLength))) as Header;
  if (header.probeIds.join() !== PROBES.map((probe) => probe.id).join()) {
    throw new Error('The bundled example was built from a different probe set. Run npm run build:example.');
  }
  const n = header.model.layerCount * header.model.intermediateSize;
  let offset = 4 + headLength;
  const floats = () => {
    const values = new Float32Array(buffer, offset, n);
    offset += n * 4;
    return values;
  };
  const norms = floats();
  const mean = floats();
  const sd = floats();
  const responses = Float32Array.from(new Int8Array(buffer, offset, n * PROBES.length), (value) => value / STEP);
  offset += responses.length;
  const width = header.shares.length;
  const contributions = Float32Array.from(new Int8Array(buffer, offset, n * width), (value, i) => (value / 127) * header.shares[i % width]);
  const cluster = new Uint8Array(buffer, offset + n * width, n).slice();
  return buildAtlas({ model: header.model, responses, norms, contributions, cluster, baseline: { mean, sd }, backend: 'example' });
}

/**
 * Explanations for every neuron of the example, kept in a second file so the
 * map appears first. Layout: u32 header length, JSON word list, then per neuron
 * LINKS × 2 words as u16, LINKS × 2 neurons as u16 (65535 for none), and their
 * cosines as i8.
 */
const LINKS = 6;
const NONE = 65535;

export function encodeNotes(notes: Explanation[]): Uint8Array {
  const words = [...new Set(notes.flatMap((note) => [...note.promotes, ...note.suppresses]))];
  const at = new Map(words.map((word, i) => [word, i]));
  let text = JSON.stringify(words);
  while (new TextEncoder().encode(text).length % 4) text += ' ';
  const head = new TextEncoder().encode(text);
  const out = new Uint8Array(4 + head.length + notes.length * LINKS * (4 * 2 + 2));
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  const table = new Uint16Array(out.buffer, 4 + head.length, notes.length * LINKS * 4).fill(NONE);
  const cosines = new Int8Array(out.buffer, 4 + head.length + table.byteLength);
  notes.forEach((note, n) => {
    [note.promotes, note.suppresses].forEach((list, s) => list.forEach((word, i) => { table[(n * 4 + s) * LINKS + i] = at.get(word)!; }));
    [note.feeds, note.fedBy].forEach((list, s) => list.forEach((link, i) => {
      table[(n * 4 + 2 + s) * LINKS + i] = link.neuron;
      cosines[(n * 2 + s) * LINKS + i] = Math.round(link.weight * 127);
    }));
  });
  return out;
}

export function decodeNotes(buffer: ArrayBuffer): (neuron: number) => Explanation {
  const headLength = new DataView(buffer).getUint32(0, true);
  const words = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headLength))) as string[];
  const count = (buffer.byteLength - 4 - headLength) / (LINKS * 10);
  const table = new Uint16Array(buffer, 4 + headLength, count * LINKS * 4);
  const cosines = new Int8Array(buffer, 4 + headLength + table.byteLength);
  return (n) => {
    const read = (slot: number) => [...table.subarray((n * 4 + slot) * LINKS, (n * 4 + slot + 1) * LINKS)];
    const links = (slot: number) => read(2 + slot)
      .map((neuron, i) => ({ neuron, weight: cosines[(n * 2 + slot) * LINKS + i] / 127 }))
      .filter((link) => link.neuron !== NONE);
    const list = (slot: number) => read(slot).filter((i) => i !== NONE).map((i) => words[i]);
    return { promotes: list(0), suppresses: list(1), feeds: links(0), fedBy: links(1) };
  };
}
