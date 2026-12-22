import { create } from 'zustand';
import { decodeSnapshot } from './ml/snapshot';
import type { Atlas, ModelSource, Reading, WorkerInMessage, WorkerOutMessage } from './types';

export type EngineState = 'off' | 'loading' | 'ready';

/** What a pointer is resting on. Shared, so a list row and its square on the map light up together. */
export interface Hover {
  neuron: number | null;
  concept: number | null;
}

interface AtlasState {
  atlas: Atlas | null;
  engine: EngineState;
  /** A model being fetched or analysed. The current atlas stays usable meanwhile. */
  job: { name: string; detail: string; progress: number } | null;
  error: string | null;

  /** Where the reader is. Mirrored in the URL, so Back works and places can be shared. */
  concept: number | null;
  neuron: number | null;
  hover: Hover;

  reading: Reading | null;
  token: number;
  readingBusy: boolean;

  openExample: () => Promise<void>;
  openModel: (source: ModelSource) => void;
  cancelJob: () => void;
  read: (text: string) => void;
  clearReading: () => void;
  setToken: (token: number) => void;
  go: (place: { concept?: number | null; neuron?: number | null }) => void;
  setHover: (hover: Partial<Hover>) => void;
  dismissError: () => void;
}

let worker: Worker | null = null;
/** Where the weights for the atlas on screen can be found. */
let source: ModelSource = { kind: 'repo', repoId: 'distilgpt2' };
let waitingText: string | null = null;
let readId = 0;

const NOWHERE = { concept: null, neuron: null, hover: { neuron: null, concept: null } };
const NO_READING = { reading: null, token: 0, readingBusy: false };

export function sourceLabel(from: ModelSource): string {
  if (from.kind === 'repo') return from.repoId;
  const parts = from.files[0]?.path.split('/').filter(Boolean) ?? [];
  return parts.length > 1 ? parts[0] : 'Local model';
}

export function neuronName(atlas: Atlas, neuron: number): string {
  const size = atlas.model.intermediateSize;
  return `L${Math.floor(neuron / size)}.${neuron % size}`;
}

export function placeToHash(atlas: Atlas, concept: number | null, neuron: number | null): string {
  const parts: string[] = [];
  if (concept !== null) parts.push(atlas.concepts[concept].id);
  if (neuron !== null) parts.push(neuronName(atlas, neuron));
  return parts.length ? `#${parts.join('/')}` : '';
}

export function parseNeuron(atlas: Atlas, text: string): number | null {
  const match = /^\s*(?:l(?:ayer)?\s*)?(\d+)[\s.,/:]+(?:n(?:euron)?\s*)?(\d+)\s*$/i.exec(text);
  if (!match) return null;
  const layer = Number(match[1]);
  const unit = Number(match[2]);
  if (layer >= atlas.model.layerCount || unit >= atlas.model.intermediateSize) return null;
  return layer * atlas.model.intermediateSize + unit;
}

export function hashToPlace(atlas: Atlas, hash: string): { concept: number | null; neuron: number | null } {
  let concept: number | null = null;
  let neuron: number | null = null;
  for (const part of decodeURIComponent(hash.replace(/^#/, '')).split('/')) {
    const index = atlas.concepts.findIndex((item) => item.id === part);
    if (index >= 0) concept = index;
    else neuron = parseNeuron(atlas, part) ?? neuron;
  }
  // A concept view only draws its own neurons, so follow the neuron if they differ.
  if (concept !== null && neuron !== null) concept = atlas.concept[neuron];
  return { concept, neuron };
}

export const useAtlas = create<AtlasState>((set, get) => {
  const send = (message: WorkerInMessage) => worker?.postMessage(message);

  const stop = () => {
    worker?.terminate();
    worker = null;
  };

  const start = (from: ModelSource, baseline?: Atlas['baseline']) => {
    stop();
    set({ engine: 'loading', error: null, job: { name: sourceLabel(from), detail: 'Starting', progress: 0 } });
    const mine = new Worker(new URL('./workers/neuronWorker.ts', import.meta.url), { type: 'module' });
    worker = mine;
    const fail = (error: string) => {
      stop();
      waitingText = null;
      set({ engine: 'off', job: null, readingBusy: false, error });
    };
    mine.onerror = (event) => fail(event.message || 'The analysis stopped unexpectedly. The browser may have run out of memory.');
    mine.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
      const message = event.data;
      switch (message.type) {
        case 'progress':
          set((s) => ({ job: s.job && { ...s.job, detail: message.detail, progress: message.progress } }));
          break;
        case 'atlas':
          source = from;
          history.replaceState(null, '', location.pathname + location.search);
          set({ atlas: message.atlas, engine: 'ready', job: null, ...NOWHERE, ...NO_READING });
          break;
        case 'ready':
          set({ engine: 'ready', job: null });
          if (waitingText !== null) {
            const text = waitingText;
            waitingText = null;
            get().read(text);
          }
          break;
        case 'reading':
          if (message.id === readId) {
            set({ reading: message.reading, token: message.reading.tokens.length - 1, readingBusy: false });
          }
          break;
        case 'read-error':
          if (message.id === readId) set({ readingBusy: false, error: message.error });
          break;
        case 'error':
          fail(message.error);
      }
    };
    send({ type: 'load', source: from, baseline });
  };

  return {
    atlas: null,
    engine: 'off',
    job: null,
    error: null,
    ...NOWHERE,
    ...NO_READING,

    async openExample() {
      try {
        const response = await fetch(`${import.meta.env.BASE_URL}example.atlas`);
        if (!response.ok) throw new Error(`The example atlas could not be loaded (${response.status}).`);
        const atlas = decodeSnapshot(await response.arrayBuffer());
        set({ atlas, ...hashToPlace(atlas, location.hash) });
      } catch (error) {
        set({ error: error instanceof Error ? error.message : String(error) });
      }
    },
    openModel(from) {
      waitingText = null;
      // Readings belong to the engine that is about to be replaced.
      set(NO_READING);
      start(from);
    },
    cancelJob() {
      stop();
      waitingText = null;
      set({ job: null, engine: 'off', readingBusy: false });
    },
    read(text) {
      const { atlas, engine, job } = get();
      if (!atlas || !text.trim()) return;
      if (engine === 'ready') {
        readId++;
        set({ readingBusy: true, error: null });
        send({ type: 'read', id: readId, text });
        return;
      }
      if (job) return;
      waitingText = text;
      set({ readingBusy: true });
      start(source, atlas.baseline);
    },
    clearReading() {
      readId++;
      set(NO_READING);
    },
    setToken(token) {
      set({ token });
    },
    go(place) {
      const { atlas, concept, neuron } = get();
      if (!atlas) return;
      const next = {
        concept: place.concept === undefined ? concept : place.concept,
        neuron: place.neuron === undefined ? neuron : place.neuron,
      };
      if (next.concept !== null && next.neuron !== null) next.concept = atlas.concept[next.neuron];
      if (next.concept === concept && next.neuron === neuron) return;
      const url = location.pathname + location.search + placeToHash(atlas, next.concept, next.neuron);
      // Stepping from neuron to neuron is one visit, or Back would replay every arrow key.
      if (neuron !== null && next.neuron !== null) history.replaceState(null, '', url);
      else history.pushState(null, '', url);
      set({ ...next, hover: { neuron: null, concept: null } });
    },
    setHover(hover) {
      const now = get().hover;
      const next = { ...now, ...hover };
      if (next.neuron !== now.neuron || next.concept !== now.concept) set({ hover: next });
    },
    dismissError() {
      set({ error: null });
    },
  };
});

export function followHistory(): () => void {
  const sync = () => {
    const { atlas } = useAtlas.getState();
    if (atlas) useAtlas.setState(hashToPlace(atlas, location.hash));
  };
  window.addEventListener('popstate', sync);
  return () => window.removeEventListener('popstate', sync);
}
