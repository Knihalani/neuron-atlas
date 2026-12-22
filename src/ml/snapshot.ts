import { PROBES } from '../probes';
import type { Atlas, ModelSpec } from '../types';
import { buildAtlas } from './analyze';

/**
 * A finished analysis small enough to ship with the app (about 1.4 MB for
 * distilgpt2). Responses are stored in 1/16 standard deviation steps.
 *
 * Layout: u32 header length, JSON header padded to 4 bytes, then
 * norms / mean / sd as f32, then neurons × probes as i8.
 */
const STEP = 16;

interface Header {
  model: ModelSpec;
  probeIds: string[];
}

export function encodeSnapshot(atlas: Atlas): Uint8Array {
  const header: Header = { model: atlas.model, probeIds: atlas.probes.map((probe) => probe.id) };
  let text = JSON.stringify(header);
  while (new TextEncoder().encode(text).length % 4) text += ' ';
  const head = new TextEncoder().encode(text);
  const n = atlas.neuronCount;
  const out = new Uint8Array(4 + head.length + n * 12 + atlas.responses.length);
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  let offset = 4 + head.length;
  for (const values of [atlas.norms, atlas.baseline.mean, atlas.baseline.sd]) {
    out.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength), offset);
    offset += values.byteLength;
  }
  const packed = new Int8Array(out.buffer, offset);
  atlas.responses.forEach((value, i) => { packed[i] = Math.max(-127, Math.min(127, Math.round(value * STEP))); });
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
  return buildAtlas({ model: header.model, responses, norms, baseline: { mean, sd }, backend: 'example' });
}
