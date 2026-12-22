import { TEXTS } from '../corpus';
import { FEATURES } from '../probes';
import type { Atlas, Explanation, Group, Guess, ModelSpec, Trace } from '../types';
import { TOPS } from './analyze';

/**
 * A finished analysis small enough to ship with the app.
 *
 * Layout: u32 header length, JSON header padded to 4 bytes, then mean / sd /
 * rest as f32, the strongest tokens as u16, then as bytes: group, match,
 * output rank, neurons × concepts in 1/127 of the largest share, and
 * groups × tokens of heat in 1/127 of the group's strongest.
 */
interface Header {
  model: ModelSpec;
  texts: string[];
  tokens: string[];
  sentences: number[];
  groups: Array<Omit<Group, 'heat' | 'id'>>;
  /** What 127 stands for, per concept and per group. */
  shares: number[];
  heats: number[];
}

const largest = (length: number, at: (i: number) => number) => {
  let most = 0;
  for (let i = 0; i < length; i++) most = Math.max(most, Math.abs(at(i)));
  return most || 1;
};
const round = (value: number) => Math.round(value * 1e4) / 1e4;
const roundGuesses = (list: Guess[]) => list.map(({ word, p }) => ({ word, p: round(p) }));

export function encodeSnapshot(atlas: Atlas): Uint8Array {
  const n = atlas.neuronCount;
  const width = atlas.concepts.length;
  const header: Header = {
    model: atlas.model,
    texts: atlas.sentences,
    tokens: atlas.tokens.map((token) => token.text),
    sentences: atlas.tokens.map((token) => token.sentence),
    groups: atlas.groups.map(({ id: _id, heat: _heat, effect, ...rest }) => ({
      ...rest,
      effect: effect && {
        ...effect, shift: round(effect.shift), control: round(effect.control),
        cases: effect.cases.map((item) => ({ at: item.at, before: roundGuesses(item.before), after: roundGuesses(item.after) })),
      },
    })),
    shares: atlas.concepts.map((_, c) => largest(n, (i) => atlas.contributions[i * width + c])),
    heats: atlas.groups.map((group) => largest(group.heat.length, (i) => group.heat[i])),
  };
  let text = JSON.stringify(header);
  while (new TextEncoder().encode(text).length % 4) text += ' ';
  const head = new TextEncoder().encode(text);
  const parts: Array<Float32Array | Uint16Array | Uint8Array | Int8Array> = [
    atlas.baseline.mean, atlas.baseline.sd, atlas.baseline.rest, atlas.tops, atlas.group,
    Uint8Array.from(atlas.match, (value) => Math.round(value * 255)),
    Uint8Array.from(atlas.outputRank, (value) => Math.round(value * 255)),
    Int8Array.from(atlas.contributions, (value, i) => Math.round((value / header.shares[i % width]) * 127)),
    ...atlas.groups.map((group, g) => Int8Array.from(group.heat, (value) => Math.round((value / header.heats[g]) * 127))),
  ];
  const out = new Uint8Array(4 + head.length + parts.reduce((sum, part) => sum + part.byteLength, 0));
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  let offset = 4 + head.length;
  for (const part of parts) {
    out.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset);
    offset += part.byteLength;
  }
  return out;
}

export function decodeSnapshot(buffer: ArrayBuffer): Atlas {
  const headLength = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headLength))) as Header;
  if (header.texts.join('\n') !== TEXTS.join('\n')) {
    throw new Error('The bundled example was built from different test text. Run npm run build:example.');
  }
  const n = header.model.layerCount * header.model.intermediateSize;
  const width = header.shares.length;
  let offset = 4 + headLength;
  const take = <T>(kind: { new (buffer: ArrayBuffer, offset: number, length: number): T; BYTES_PER_ELEMENT: number }, length: number): T => {
    const view = new kind(buffer, offset, length);
    offset += length * kind.BYTES_PER_ELEMENT;
    return view;
  };
  const baseline = { mean: take(Float32Array, n), sd: take(Float32Array, n), rest: take(Float32Array, n) };
  const tops = take(Uint16Array, n * TOPS);
  const group = take(Uint8Array, n);
  const match = Float32Array.from(take(Uint8Array, n), (value) => value / 255);
  const outputRank = Float32Array.from(take(Uint8Array, n), (value) => value / 255);
  const contributions = Float32Array.from(take(Int8Array, n * width), (value, i) => (value / 127) * header.shares[i % width]);
  return {
    model: header.model, neuronCount: n, sentences: header.texts,
    tokens: header.tokens.map((text, i) => ({ text, sentence: header.sentences[i] })),
    groups: header.groups.map((item, id) => ({
      ...item, id, heat: Float32Array.from(take(Int8Array, header.tokens.length), (value) => (value / 127) * header.heats[id]),
    })),
    group, match, tops, concepts: FEATURES, contributions, outputRank, baseline, backend: 'example', warnings: [],
  };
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

/**
 * Whole traces of a few sentences, so the example can be explored without its
 * weights. Large arrays are stored in one byte per number, on a square-root
 * scale that keeps small values distinct. Layout: u32 header length, JSON
 * header padded to 4 bytes, then each trace's arrays in the order below.
 */
const PACKED = ['activations', 'stream'] as const;
const EXACT = ['score', 'startPush', 'attentionPush', 'neuronsPush', 'headPush', 'moverPush'] as const;

type TraceHead = Pick<Trace, 'text' | 'tokens' | 'lead' | 'stops' | 'guesses'> & { most: number[]; lengths: number[] };

export function encodeTraces(traces: Trace[]): Uint8Array {
  const parts: Uint8Array[] = [];
  const raw = (view: ArrayBufferView) => {
    const bytes = new Uint8Array(Math.ceil(view.byteLength / 4) * 4);
    bytes.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
    parts.push(bytes);
  };
  const heads = traces.map((trace): TraceHead => {
    const most = PACKED.map((name) => largest(trace[name].length, (i) => trace[name][i]));
    EXACT.forEach((name) => raw(trace[name]));
    raw(trace.movers);
    PACKED.forEach((name, k) => raw(Int8Array.from(trace[name], (value) => Math.round(Math.sign(value) * Math.sqrt(Math.abs(value) / most[k]) * 127))));
    raw(trace.attention);
    return {
      text: trace.text, tokens: trace.tokens, lead: trace.lead, stops: trace.stops, guesses: trace.guesses.map((list) => list.map(roundGuesses)), most,
      lengths: [...EXACT.map((name) => trace[name].length), trace.movers.length, ...PACKED.map((name) => trace[name].length), trace.attention.length],
    };
  });
  let text = JSON.stringify(heads);
  while (new TextEncoder().encode(text).length % 4) text += ' ';
  const head = new TextEncoder().encode(text);
  const out = new Uint8Array(4 + head.length + parts.reduce((sum, part) => sum + part.length, 0));
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  let offset = 4 + head.length;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

export function decodeTraces(buffer: ArrayBuffer): Trace[] {
  const headLength = new DataView(buffer).getUint32(0, true);
  const heads = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headLength))) as TraceHead[];
  let offset = 4 + headLength;
  return heads.map(({ most, lengths, ...rest }) => {
    let k = 0;
    const take = <T>(kind: { new (buffer: ArrayBuffer, offset: number, length: number): T; BYTES_PER_ELEMENT: number }): T => {
      const length = lengths[k++];
      const view = new kind(buffer, offset, length);
      offset += Math.ceil((length * kind.BYTES_PER_ELEMENT) / 4) * 4;
      return view;
    };
    const exact = Object.fromEntries(EXACT.map((name) => [name, take(Float32Array)])) as Pick<Trace, typeof EXACT[number]>;
    const movers = take(Uint32Array);
    const packed = Object.fromEntries(PACKED.map((name, i) => [name, Float32Array.from(take(Int8Array), (value) => Math.sign(value) * (value / 127) ** 2 * most[i])])) as Pick<Trace, typeof PACKED[number]>;
    return { ...rest, ...exact, movers, ...packed, attention: take(Uint8Array), off: null };
  });
}
