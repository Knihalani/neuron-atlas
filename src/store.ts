import { create } from 'zustand';
import { decodeNotes, decodeSnapshot } from './ml/snapshot';
import type { Atlas, Explanation, ModelSource, Reading, WorkerInMessage, WorkerOutMessage } from './types';

export type EngineState = 'off' | 'loading' | 'ready';

/** Where the reader is. Mirrored in the URL, so Back works and places can be shared. */
export interface Place {
  concept: number | null;
  cluster: number | null;
  layer: number | null;
  neuron: number | null;
}

/** What a pointer is resting on. Shared, so a list row and its pillar light up together. */
export interface Hover {
  neuron: number | null;
  concept: number | null;
  cluster: number | null;
}

interface AtlasState extends Place {
  atlas: Atlas | null;
  engine: EngineState;
  /** A model being fetched or analysed. The current atlas stays usable meanwhile. */
  job: { name: string; detail: string; progress: number } | null;
  error: string | null;

  hover: Hover;
  view: 'space' | 'flat';
  /** With a concept chosen: show what responds to it, or what makes the model express it. */
  lens: 'response' | 'contribution';
  /** What the chosen neuron does to the rest of the model, once known. */
  explanation: (Explanation & { neuron: number }) | null;

  reading: Reading | null;
  token: number;
  readingBusy: boolean;
  playing: boolean;

  openExample: () => Promise<void>;
  openModel: (source: ModelSource) => void;
  cancelJob: () => void;
  read: (text: string) => void;
  clearReading: () => void;
  setToken: (token: number) => void;
  setPlaying: (playing: boolean) => void;
  setView: (view: AtlasState['view']) => void;
  setLens: (lens: AtlasState['lens']) => void;
  go: (place: Partial<Place>) => void;
  setHover: (hover: Partial<Hover>) => void;
  dismissError: () => void;
}

let worker: Worker | null = null;
/** Where the weights for the atlas on screen can be found. */
let source: ModelSource = { kind: 'repo', repoId: 'distilgpt2' };
let waitingText: string | null = null;
let readId = 0;

/** Explanations shipped with the example. Other models are explained by the worker, on request. */
let notes: ReturnType<typeof decodeNotes> | null = null;

const NO_HOVER: Hover = { neuron: null, concept: null, cluster: null };
const START: Place = { concept: null, cluster: null, layer: null, neuron: null };
const NOWHERE = { ...START, hover: NO_HOVER, explanation: null };
const NO_READING = { reading: null, token: 0, readingBusy: false, playing: false };

export function sourceLabel(from: ModelSource): string {
  if (from.kind === 'repo') return from.repoId;
  const parts = from.files[0]?.path.split('/').filter(Boolean) ?? [];
  return parts.length > 1 ? parts[0] : 'Local model';
}

export function neuronName(atlas: Atlas, neuron: number): string {
  const size = atlas.model.intermediateSize;
  return `L${Math.floor(neuron / size)}.${neuron % size}`;
}

export function placeToHash(atlas: Atlas, { concept, cluster, layer, neuron }: Place): string {
  const parts: string[] = [];
  if (concept !== null) parts.push(atlas.concepts[concept].id);
  if (cluster !== null) parts.push(`group-${cluster + 1}`);
  if (layer !== null) parts.push(`layer-${layer}`);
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

export function hashToPlace(atlas: Atlas, hash: string): Place {
  const place = { ...START };
  for (const part of decodeURIComponent(hash.replace(/^#/, '')).split('/')) {
    const concept = atlas.concepts.findIndex((item) => item.id === part);
    const [, kind, number] = /^(group|layer)-(\d+)$/.exec(part) ?? [];
    if (concept >= 0) place.concept = concept;
    else if (kind === 'group' && atlas.clusters[Number(number) - 1]) place.cluster = Number(number) - 1;
    else if (kind === 'layer' && Number(number) < atlas.model.layerCount) place.layer = Number(number);
    else place.neuron = parseNeuron(atlas, part) ?? place.neuron;
  }
  if (place.concept !== null) place.cluster = null;
  return place;
}

export const useAtlas = create<AtlasState>((set, get) => {
  const send = (message: WorkerInMessage) => worker?.postMessage(message);

  /** Looks up what the chosen neuron does, from the bundled notes or the running model. */
  const explain = () => {
    const { neuron, explanation, engine } = get();
    if (neuron === null || explanation?.neuron === neuron) return;
    if (notes) set({ explanation: { ...notes(neuron), neuron } });
    else if (engine === 'ready') send({ type: 'explain', neuron });
  };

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
          notes = null;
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
          // Start at the first word and play, so the sentence is seen moving through the model.
          if (message.id === readId) set({ reading: message.reading, token: 0, readingBusy: false, playing: message.reading.tokens.length > 1 });
          break;
        case 'explanation':
          if (message.neuron === get().neuron) set({ explanation: { ...message.explanation, neuron: message.neuron } });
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

  // Runs after the first state exists, then whenever the choice of neuron or the engine changes.
  queueMicrotask(() => useAtlas.subscribe((now, before) => {
    if (now.neuron !== before.neuron || now.engine !== before.engine) explain();
  }));

  return {
    atlas: null,
    engine: 'off',
    job: null,
    error: null,
    ...NOWHERE,
    ...NO_READING,
    view: 'space',
    lens: 'response',

    async openExample() {
      try {
        const response = await fetch(`${import.meta.env.BASE_URL}example.atlas`);
        if (!response.ok) throw new Error(`The example atlas could not be loaded (${response.status}).`);
        const atlas = decodeSnapshot(await response.arrayBuffer());
        set({ atlas, ...hashToPlace(atlas, location.hash) });
        // The map comes first. These only add to what a chosen neuron says about itself.
        const more = await fetch(`${import.meta.env.BASE_URL}example.notes`);
        if (!more.ok || get().atlas !== atlas) return;
        notes = decodeNotes(await more.arrayBuffer());
        explain();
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
    setPlaying(playing) {
      const { reading, token } = get();
      set({ playing, token: playing && reading && token === reading.tokens.length - 1 ? 0 : token });
    },
    setView(view) {
      set({ view });
    },
    setLens(lens) {
      set({ lens });
    },
    go(place) {
      const { atlas, concept, cluster, layer, neuron } = get();
      if (!atlas) return;
      const now = { concept, cluster, layer, neuron };
      const next = { ...now, ...place };
      // A concept and a group are two ways of asking about the same neurons. The newest question wins.
      if (place.concept != null) next.cluster = null;
      else if (place.cluster != null) next.concept = null;
      if (next.layer !== null && next.neuron !== null && place.neuron != null) next.layer = Math.floor(next.neuron / atlas.model.intermediateSize);
      const hash = placeToHash(atlas, next);
      if (hash === placeToHash(atlas, now)) return;
      const url = location.pathname + location.search + hash;
      // Stepping from neuron to neuron is one visit, or Back would replay every arrow key.
      if (neuron !== null && next.neuron !== null) history.replaceState(null, '', url);
      else history.pushState(null, '', url);
      set({ ...next, hover: NO_HOVER });
    },
    setHover(hover) {
      const now = get().hover;
      const next = { ...now, ...hover };
      if (next.neuron !== now.neuron || next.concept !== now.concept || next.cluster !== now.cluster) set({ hover: next });
    },
    dismissError() {
      set({ error: null });
    },
  };
});

export function followHistory(): () => void {
  const sync = () => {
    const { atlas } = useAtlas.getState();
    if (atlas) useAtlas.setState({ ...hashToPlace(atlas, location.hash), hover: NO_HOVER });
  };
  window.addEventListener('popstate', sync);
  return () => window.removeEventListener('popstate', sync);
}
