import { create } from 'zustand';
import { NO_TOKEN, TOPS } from './ml/analyze';
import { decodeNotes, decodeSnapshot, decodeTraces } from './ml/snapshot';
import type { Atlas, Effect, Explanation, ModelSource, Trace, WorkerInMessage, WorkerOutMessage } from './types';

export type EngineState = 'off' | 'loading' | 'ready';

/** What is open. At most one of these is set. Mirrored in the URL, so Back works and places can be shared. */
export interface Place {
  group: number | null;
  neuron: number | null;
  trait: number | null;
  /** Counted across layers, like neurons. */
  head: number | null;
  layer: number | null;
}

interface AtlasState extends Place {
  atlas: Atlas | null;
  engine: EngineState;
  /** A model being fetched or analysed. The current atlas stays usable meanwhile. */
  job: { name: string; detail: string; progress: number } | null;
  error: string | null;

  /** What a pointer is resting on. Shared, so a list row and its place in the model light up together. */
  hover: { group: number | null; neuron: number | null; head: number | null };
  /** The open group is switched off. */
  off: boolean;
  /** What the chosen neuron does to the rest of the model, once known. */
  explanation: (Explanation & { neuron: number }) | null;
  /** Experiments on single neurons, run on request. */
  neuronEffect: { neuron: number; effect: Effect | null } | null;

  trace: Trace | null;
  /** The word whose guess is on show. */
  token: number;
  busy: boolean;
  /** What neuron cells show: how strongly each fired, or how far it pushed the guess. */
  show: 'activity' | 'push';
  tab: 'word' | 'groups' | 'traits';
  /** Finished traces that come with the example. */
  examples: Trace[];

  openExample: () => Promise<void>;
  openModel: (source: ModelSource) => void;
  cancelJob: () => void;
  read: (text: string) => void;
  openTrace: (trace: Trace) => void;
  setToken: (token: number) => void;
  setShow: (show: AtlasState['show']) => void;
  setTab: (tab: AtlasState['tab']) => void;
  setOff: (off: boolean) => void;
  testNeuron: (neuron: number) => void;
  go: (place: Partial<Place>) => void;
  back: () => void;
  setHover: (hover: Partial<AtlasState['hover']>) => void;
  dismissError: () => void;
}

let worker: Worker | null = null;
/** Where the weights for the atlas on screen can be found. */
let source: ModelSource = { kind: 'repo', repoId: 'distilgpt2' };
let waiting: (() => void) | null = null;
let readId = 0;
/** Where to go back to from a neuron or head opened from a list. */
let cameFrom: Place | null = null;

/** Explanations shipped with the example. Other models are explained by the worker, on request. */
let notes: ReturnType<typeof decodeNotes> | null = null;

const NO_HOVER = { neuron: null, group: null, head: null };
const START: Place = { group: null, neuron: null, trait: null, head: null, layer: null };
const NOWHERE = { ...START, hover: NO_HOVER, explanation: null, neuronEffect: null, off: false };
/** What a newly mapped model reads first. */
const FIRST = 'He picked up his guitar and began to';

export function sourceLabel(from: ModelSource): string {
  if (from.kind === 'repo') return from.repoId;
  const parts = from.files[0]?.path.split('/').filter(Boolean) ?? [];
  return parts.length > 1 ? parts[0] : 'Local model';
}

export function neuronName(atlas: Atlas, neuron: number): string {
  const size = atlas.model.intermediateSize;
  return `L${Math.floor(neuron / size)}.${neuron % size}`;
}

/** Heads are named the way papers name them: layer, then head. */
export const headName = (atlas: Atlas, head: number) => `Layer ${Math.floor(head / atlas.model.headCount)}, head ${head % atlas.model.headCount}`;

export function placeToHash(atlas: Atlas, { group, neuron, trait, head, layer }: Place): string {
  if (neuron !== null) return `#${neuronName(atlas, neuron).toLowerCase().replace('.', '-')}`;
  if (head !== null) return `#l${Math.floor(head / atlas.model.headCount)}-h${head % atlas.model.headCount}`;
  if (layer !== null) return `#layer-${layer}`;
  if (group !== null) return `#${atlas.groups[group].pattern}`;
  return trait !== null ? `#trait-${atlas.concepts[trait].id}` : '';
}

export function parseNeuron(atlas: Atlas, text: string): number | null {
  const match = /^\s*(?:l(?:ayer)?\s*)?(\d+)[\s.,/:-]+(?:n(?:euron)?\s*)?(\d+)\s*$/i.exec(text);
  if (!match) return null;
  const layer = Number(match[1]);
  const unit = Number(match[2]);
  if (layer >= atlas.model.layerCount || unit >= atlas.model.intermediateSize) return null;
  return layer * atlas.model.intermediateSize + unit;
}

export function hashToPlace(atlas: Atlas, hash: string): Place {
  const name = hash.replace(/^#/, '');
  const { layerCount, headCount } = atlas.model;
  const [, l, h] = /^l(\d+)-h(\d+)$/.exec(name) ?? [];
  if (h && Number(l) < layerCount && Number(h) < headCount) return { ...START, head: Number(l) * headCount + Number(h) };
  const layer = Number(/^layer-(\d+)$/.exec(name)?.[1] ?? NaN);
  if (layer < layerCount) return { ...START, layer };
  const neuron = parseNeuron(atlas, name);
  if (neuron !== null) return { ...START, neuron };
  const group = atlas.groups.findIndex((item) => item.pattern === name);
  if (group >= 0) return { ...START, group };
  const trait = atlas.concepts.findIndex((item) => `trait-${item.id}` === name);
  return { ...START, trait: trait >= 0 ? trait : null };
}

/** The tokens a neuron fires hardest on, strongest first. */
export const topTokens = (atlas: Atlas, neuron: number) => [...atlas.tops.subarray(neuron * TOPS, (neuron + 1) * TOPS)].filter((t) => t !== NO_TOKEN);

export const useAtlas = create<AtlasState>((set, get) => {
  const send = (message: WorkerInMessage) => worker?.postMessage(message);

  /** Fetches whatever the current choice needs and does not have yet. */
  const fill = () => {
    const { atlas, group, neuron, explanation, engine } = get();
    if (!atlas) return;
    if (neuron !== null && explanation?.neuron !== neuron) {
      if (notes) set({ explanation: { ...notes(neuron), neuron } });
      else if (engine === 'ready') send({ type: 'explain', neuron });
    }
    if (group !== null && engine === 'ready' && !atlas.groups[group].effect && atlas.groups[group].family !== 'unclear') send({ type: 'effect', target: { group } });
  };

  const stop = () => {
    worker?.terminate();
    worker = null;
  };

  const start = (from: ModelSource, known?: Atlas) => {
    stop();
    set({ engine: 'loading', error: null, job: { name: sourceLabel(from), detail: 'Starting', progress: 0 } });
    const mine = new Worker(new URL('./workers/neuronWorker.ts', import.meta.url), { type: 'module' });
    worker = mine;
    const fail = (error: string) => {
      stop();
      waiting = null;
      set({ engine: 'off', job: null, busy: false, neuronEffect: null, error });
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
          set({ atlas: message.atlas, engine: 'ready', job: null, ...NOWHERE, trace: null, examples: [], tab: 'word' });
          sendRead(FIRST);
          break;
        case 'ready':
          set({ engine: 'ready', job: null });
          waiting?.();
          waiting = null;
          break;
        case 'trace':
          if (message.id !== readId) break;
          // The same sentence again, with a group switched off or on, stays on the same word.
          set((s) => ({ trace: message.trace, busy: false, token: s.trace?.text === message.trace.text ? s.token : message.trace.tokens.length - 1 }));
          break;
        case 'explanation':
          if (message.neuron === get().neuron) set({ explanation: { ...message.explanation, neuron: message.neuron } });
          break;
        case 'effect': {
          const { target, effect } = message;
          if ('neuron' in target) {
            if (get().neuronEffect?.neuron === target.neuron) set({ neuronEffect: { neuron: target.neuron, effect } });
          } else {
            set((s) => ({ atlas: s.atlas && { ...s.atlas, groups: s.atlas.groups.map((item) => (item.id === target.group ? { ...item, effect } : item)) } }));
          }
          break;
        }
        case 'read-error':
          if (message.id === readId) set({ busy: false, error: message.error });
          break;
        case 'error':
          fail(message.error);
      }
    };
    send({ type: 'load', source: from, atlas: known && { baseline: known.baseline, group: known.group, tokens: known.tokens, groups: known.groups, tops: known.tops } });
  };

  /** Runs now if the model is loaded, else loads it first. */
  const withEngine = (then: () => void) => {
    const { engine, job, atlas } = get();
    if (engine === 'ready') return then();
    waiting = then;
    if (!job && atlas) start(source, atlas);
  };

  const sendRead = (text: string) => {
    const { group, off } = get();
    readId++;
    set({ busy: true, error: null });
    send({ type: 'read', id: readId, text, off: off ? group : null });
  };

  // Runs after the first state exists, then whenever a choice or the engine changes.
  queueMicrotask(() => useAtlas.subscribe((now, before) => {
    if (now.neuron !== before.neuron || now.group !== before.group || now.engine !== before.engine) fill();
    // A live model really runs again without the group. The example can only show its stored run.
    const held = now.off ? now.group : null;
    if (now.engine === 'ready' && now.trace && !now.busy && held !== now.trace.off) sendRead(now.trace.text);
  }));

  return {
    atlas: null,
    engine: 'off',
    job: null,
    error: null,
    ...NOWHERE,
    trace: null,
    token: 0,
    busy: false,
    show: 'activity',
    tab: 'word',
    examples: [],

    async openExample() {
      try {
        const [response, traces] = await Promise.all(['example-atlas.bin', 'example-traces.bin'].map((file) => fetch(import.meta.env.BASE_URL + file)));
        if (!response.ok || !traces.ok) throw new Error('The example could not be loaded. Reload the page to try again.');
        const atlas = decodeSnapshot(await response.arrayBuffer());
        const examples = decodeTraces(await traces.arrayBuffer());
        set({ atlas, examples, trace: examples[0], token: examples[0].tokens.length - 1, ...hashToPlace(atlas, location.hash) });
        // The scene comes first. These only add to what a chosen neuron says about itself.
        const more = await fetch(`${import.meta.env.BASE_URL}example-notes.bin`);
        if (!more.ok || get().atlas !== atlas) return;
        notes = decodeNotes(await more.arrayBuffer());
        fill();
      } catch (error) {
        set({ error: error instanceof Error ? error.message : String(error) });
      }
    },
    openModel(from) {
      waiting = null;
      set({ busy: false });
      start(from);
    },
    cancelJob() {
      stop();
      waiting = null;
      set({ job: null, engine: 'off', busy: false, neuronEffect: null });
    },
    read(text) {
      if (!get().atlas || !text.trim()) return;
      set({ busy: true, error: null });
      withEngine(() => sendRead(text));
    },
    openTrace(trace) {
      readId++;
      set({ trace, token: trace.tokens.length - 1, busy: false });
    },
    setToken(token) {
      set({ token });
    },
    setShow(show) {
      set({ show });
    },
    setTab(tab) {
      set({ tab });
    },
    setOff(off) {
      set({ off });
    },
    testNeuron(neuron) {
      set({ neuronEffect: { neuron, effect: null } });
      withEngine(() => send({ type: 'effect', target: { neuron } }));
    },
    go(place) {
      const { atlas, group, neuron, trait, head, layer } = get();
      if (!atlas) return;
      const now = { group, neuron, trait, head, layer };
      const next = { ...START, ...place };
      const hash = placeToHash(atlas, next);
      if (hash === placeToHash(atlas, now)) return;
      const url = location.pathname + location.search + hash;
      const deep = next.neuron !== null || next.head !== null;
      if (deep && neuron === null && head === null) cameFrom = now;
      // Stepping from neuron to neuron is one visit, or Back would replay every click.
      if (neuron !== null && next.neuron !== null) history.replaceState(null, '', url);
      else history.pushState(null, '', url);
      set({ ...next, hover: NO_HOVER, ...(next.group === group ? {} : { off: false }) });
    },
    back() {
      const { neuron, head, go } = get();
      go(neuron !== null || head !== null ? cameFrom ?? {} : {});
    },
    setHover(hover) {
      const now = get().hover;
      const next = { ...now, ...hover };
      if (next.neuron !== now.neuron || next.group !== now.group || next.head !== now.head) set({ hover: next });
    },
    dismissError() {
      set({ error: null });
    },
  };
});

export function followHistory(): () => void {
  const sync = () => {
    const { atlas } = useAtlas.getState();
    if (atlas) useAtlas.setState({ ...hashToPlace(atlas, location.hash), hover: NO_HOVER, off: false });
  };
  window.addEventListener('popstate', sync);
  return () => window.removeEventListener('popstate', sync);
}
