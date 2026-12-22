import { create } from 'zustand';
import { NO_TOKEN, peak, TOPS } from './ml/analyze';
import { decodeNotes, decodeSnapshot } from './ml/snapshot';
import type { Atlas, Effect, Explanation, ModelSource, Reading, WorkerInMessage, WorkerOutMessage } from './types';

export type EngineState = 'off' | 'loading' | 'ready';

/** Where the reader is. Mirrored in the URL, so Back works and places can be shared. A chosen neuron always has its group open. */
export interface Place {
  group: number | null;
  neuron: number | null;
  trait: number | null;
}

interface AtlasState extends Place {
  atlas: Atlas | null;
  engine: EngineState;
  /** A model being fetched or analysed. The current atlas stays usable meanwhile. */
  job: { name: string; detail: string; progress: number } | null;
  error: string | null;

  /** What a pointer is resting on. Shared, so a list row and its cluster light up together. */
  hover: { group: number | null; neuron: number | null };
  /** The open group is switched off, in the scene and in its experiment. */
  off: boolean;
  /** What the chosen neuron does to the rest of the model, once known. */
  explanation: (Explanation & { neuron: number }) | null;
  /** Experiments on single neurons, run on request. */
  neuronEffect: { neuron: number; effect: Effect | null } | null;

  reading: Reading | null;
  /** The word being read, or null when the sentence is at rest and the scene shows its own colours. */
  token: number | null;
  readingBusy: boolean;
  playing: boolean;

  openExample: () => Promise<void>;
  openModel: (source: ModelSource) => void;
  cancelJob: () => void;
  read: (text: string) => void;
  readExample: (sentence?: number) => void;
  clearReading: () => void;
  setToken: (token: number | null) => void;
  setPlaying: (playing: boolean) => void;
  setOff: (off: boolean) => void;
  testNeuron: (neuron: number) => void;
  go: (place: Partial<Place>) => void;
  back: () => void;
  setHover: (hover: { group?: number | null; neuron?: number | null }) => void;
  dismissError: () => void;
}

let worker: Worker | null = null;
/** Where the weights for the atlas on screen can be found. */
let source: ModelSource = { kind: 'repo', repoId: 'distilgpt2' };
let waiting: (() => void) | null = null;
let readId = 0;
let exampleAt = 0;

/** Explanations shipped with the example. Other models are explained by the worker, on request. */
let notes: ReturnType<typeof decodeNotes> | null = null;

const NO_HOVER = { neuron: null, group: null };
const START: Place = { group: null, neuron: null, trait: null };
const NOWHERE = { ...START, hover: NO_HOVER, explanation: null, neuronEffect: null, off: false };
const NO_READING = { reading: null, token: null, readingBusy: false, playing: false };

/** Sentences worth opening with: short, plain, and each sets off several different groups. */
const SHOWCASE = ['Add 3 cups', 'Maria Lopez', 'He ran, jumped', 'I have never', 'We drove', 'for (int i', 'What a terrible', 'If it rains'];

export function sourceLabel(from: ModelSource): string {
  if (from.kind === 'repo') return from.repoId;
  const parts = from.files[0]?.path.split('/').filter(Boolean) ?? [];
  return parts.length > 1 ? parts[0] : 'Local model';
}

export function neuronName(atlas: Atlas, neuron: number): string {
  const size = atlas.model.intermediateSize;
  return `L${Math.floor(neuron / size)}.${neuron % size}`;
}

export function placeToHash(atlas: Atlas, { group, neuron, trait }: Place): string {
  if (neuron !== null) return `#${neuronName(atlas, neuron).toLowerCase().replace('.', '-')}`;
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
  const neuron = parseNeuron(atlas, name);
  if (neuron !== null) return { group: atlas.group[neuron], neuron, trait: null };
  const group = atlas.groups.findIndex((item) => item.pattern === name);
  if (group >= 0) return { group, neuron: null, trait: null };
  const trait = atlas.concepts.findIndex((item) => `trait-${item.id}` === name);
  return { group: null, neuron: null, trait: trait >= 0 ? trait : null };
}

/** The tokens a neuron fires hardest on, strongest first. */
export const topTokens = (atlas: Atlas, neuron: number) => [...atlas.tops.subarray(neuron * TOPS, (neuron + 1) * TOPS)].filter((t) => t !== NO_TOKEN);

/** One of the test sentences, read from the finished analysis. */
export function storedReading(atlas: Atlas, sentence: number): Reading {
  const first = atlas.tokens.findIndex((token) => token.sentence === sentence);
  const tokens = atlas.tokens.filter((token) => token.sentence === sentence).map((token) => token.text);
  const levels = atlas.groups.map(({ heat }) => {
    const most = peak(heat);
    // A model's very first word sets everything off at once, which says nothing about the word.
    return heat.slice(first, first + tokens.length).map((value, i) => (i ? value / most : 0));
  });
  return { text: atlas.sentences[sentence], tokens, levels, responses: null, guesses: atlas.guesses?.slice(first, first + tokens.length) ?? [], without: null };
}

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
      set({ engine: 'off', job: null, readingBusy: false, neuronEffect: null, error });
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
          waiting?.();
          waiting = null;
          break;
        case 'reading':
          if (message.id !== readId) break;
          set((s) => {
            // The same sentence again, with a group switched off or on: stay on the same word.
            const same = s.reading?.text === message.reading.text && s.reading.responses;
            return { reading: message.reading, readingBusy: false, ...(same ? {} : { token: 0, playing: message.reading.tokens.length > 1 }) };
          });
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
          if (message.id === readId) set({ readingBusy: false, error: message.error });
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
    const { atlas, group } = get();
    readId++;
    set({ readingBusy: true, error: null });
    send({ type: 'read', id: readId, text, off: group !== null && atlas?.groups[group].family !== 'unclear' ? group : null });
  };

  // Runs after the first state exists, then whenever a choice or the engine changes.
  queueMicrotask(() => useAtlas.subscribe((now, before) => {
    if (now.neuron !== before.neuron || now.group !== before.group || now.engine !== before.engine) fill();
    if (now.group !== before.group && now.group !== null && now.engine === 'ready' && now.reading?.responses) sendRead(now.reading.text);
  }));

  return {
    atlas: null,
    engine: 'off',
    job: null,
    error: null,
    ...NOWHERE,
    ...NO_READING,

    async openExample() {
      try {
        const response = await fetch(`${import.meta.env.BASE_URL}example-atlas.bin`);
        if (!response.ok) throw new Error(`The example atlas could not be loaded (${response.status}).`);
        const atlas = decodeSnapshot(await response.arrayBuffer());
        set({ atlas, ...hashToPlace(atlas, location.hash) });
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
      // Readings belong to the engine that is about to be replaced.
      set(NO_READING);
      start(from);
    },
    cancelJob() {
      stop();
      waiting = null;
      set({ job: null, engine: 'off', readingBusy: false, neuronEffect: null });
    },
    read(text) {
      if (!get().atlas || !text.trim()) return;
      set({ readingBusy: true, error: null });
      withEngine(() => sendRead(text));
    },
    readExample(sentence) {
      const { atlas } = get();
      if (!atlas) return;
      const opening = SHOWCASE[exampleAt % SHOWCASE.length];
      if (sentence === undefined) exampleAt++;
      const pick = sentence ?? atlas.sentences.findIndex((text) => text.startsWith(opening));
      readId++;
      set({ reading: storedReading(atlas, pick), token: 0, playing: true, readingBusy: false });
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
      const restart = playing && reading && (token === null || token === reading.tokens.length - 1);
      set({ playing, token: restart ? 0 : token });
    },
    setOff(off) {
      set({ off });
    },
    testNeuron(neuron) {
      set({ neuronEffect: { neuron, effect: null } });
      withEngine(() => send({ type: 'effect', target: { neuron } }));
    },
    go(place) {
      const { atlas, group, neuron, trait } = get();
      if (!atlas) return;
      const now = { group, neuron, trait };
      let next = { ...START, ...place };
      if (next.neuron !== null) next = { group: atlas.group[next.neuron], neuron: next.neuron, trait: null };
      const hash = placeToHash(atlas, next);
      if (hash === placeToHash(atlas, now)) return;
      const url = location.pathname + location.search + hash;
      // Stepping from neuron to neuron is one visit, or Back would replay every click.
      if (neuron !== null && next.neuron !== null) history.replaceState(null, '', url);
      else history.pushState(null, '', url);
      set({ ...next, hover: NO_HOVER, ...(next.group === group ? {} : { off: false }) });
    },
    back() {
      const { neuron, group, trait, go, token, setToken } = get();
      if (neuron !== null) go({ group });
      else if (group !== null || trait !== null) go({});
      else if (token !== null) {
        set({ playing: false });
        setToken(null);
      }
    },
    setHover(hover) {
      const now = get().hover;
      const next = { ...now, ...hover };
      if (next.neuron !== now.neuron || next.group !== now.group) set({ hover: next });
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
