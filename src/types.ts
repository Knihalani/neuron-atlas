import type { Family } from './corpus';

/** Everything an engine needs to know to run a model, whatever family it came from. */
export interface ModelSpec {
  architecture: string;
  name: string;
  parameterCount: number;
  hiddenSize: number;
  layerCount: number;
  headCount: number;
  /** Fewer than headCount when query heads share keys and values. */
  kvHeadCount: number;
  headDim: number;
  intermediateSize: number;
  vocabSize: number;
  maxSequence: number;
  activation: 'gelu-new' | 'gelu' | 'relu' | 'silu';
  /** The MLP multiplies its activation by a second projection (Llama style). */
  gated: boolean;
  norm: 'layer' | 'rms';
  normEps: number;
  rotary?: { dims: number; theta: number };
  positionOffset: number;
  scaleAttention: boolean;
  parallelResidual: boolean;
  /** Where each head's query, key and value sit inside one row of their combined projection. */
  qkv: { width: number; qStride: number; kBase: number; vBase: number; kvStride: number };
}

export interface Probe {
  id: string;
  feature: string;
  polarity: 1 | -1;
  group: string;
  prompt: string;
  target: string;
  hint: string;
}

/** A trait of text the model can express, tested with matched pairs of sentences. */
export interface FeatureSpec {
  id: string;
  label: string;
  description: string;
}

export interface Guess { word: string; p: number }

/** One place in the test text, with the model's next-word guesses there before and after a change. */
export interface EffectCase {
  /** Index into the atlas's tokens: the last token the model had read. */
  at: number;
  before: Guess[];
  after: Guess[];
}

/** What happened when some neurons were switched off at the places they fire hardest. */
export interface Effect {
  /** Average share of the model's next-word guess that moved, 0 to 1. */
  shift: number;
  /** The same for an equal number of neurons picked at random. */
  control: number;
  /** Words that lost most when the neurons were off, and words that gained. */
  helps: string[];
  holds: string[];
  cases: EffectCase[];
}

/** Neurons with the same trigger. */
export interface Group {
  id: number;
  pattern: string;
  label: string;
  family: Family;
  size: number;
  /** Members in each layer. */
  layers: number[];
  /** Average response of the members at every token of the test text. */
  heat: Float32Array;
  effect?: Effect;
}

export interface CorpusToken { text: string; sentence: number }

export interface Atlas {
  model: ModelSpec;
  neuronCount: number;
  sentences: string[];
  tokens: CorpusToken[];
  groups: Group[];
  group: Uint8Array;
  /** Correlation between a neuron's firing and its group's trigger. */
  match: Float32Array;
  /** neurons × TOPS: the tokens it fires hardest on, one per sentence. NO_TOKEN where it never fires. */
  tops: Uint16Array;
  concepts: FeatureSpec[];
  /** neurons × concepts: share of the model's own separation of the concept that this neuron supplies. */
  contributions: Float32Array;
  /** Rank, 0 to 1, of how strongly each neuron writes to the output. */
  outputRank: Float32Array;
  baseline: Baseline;
  backend: 'webgpu' | 'cpu' | 'example';
  warnings: string[];
}

export interface Baseline {
  /** Mean and spread of each neuron's firing over the test text. */
  mean: Float32Array;
  sd: Float32Array;
  /** Mean signed activation: what a neuron is held at when switched off. */
  rest: Float32Array;
}

/** What one neuron's own weights say about it. */
export interface Explanation {
  promotes: string[];
  suppresses: string[];
  /** Later neurons listening for what this one writes, and earlier ones writing what it listens for. Weight is a cosine. */
  feeds: Array<{ neuron: number; weight: number }>;
  fedBy: Array<{ neuron: number; weight: number }>;
}

/** One sentence's whole trip through the model. T tokens, L layers, H heads, N neurons. */
export interface Trace {
  text: string;
  tokens: string[];
  /** Tokens the tokenizer puts in front by itself. */
  lead: number;
  /** T × N: every neuron's activation. */
  activations: Float32Array;
  /** (L + 1) × T × hidden size: the residual stream entering each layer, then leaving the last. */
  stream: Float32Array;
  /** L × H × T × T, out of 255: how much of each token (last axis) a head reads at each token. */
  attention: Uint8Array;
  /** Stream positions, 0 to L, at which the best guess so far was read out. */
  stops: number[];
  /** By token, then by stop: the likeliest next words. The last stop is the model's real answer. */
  guesses: Guess[][][];
  /** What made the best guess's score, by token. Everything adds up to `score`, in logits above the average word. */
  score: Float32Array;
  /** T: from the word and position themselves. */
  startPush: Float32Array;
  /** T × L: from attention and from the neurons, each with its layer's constant offset. */
  attentionPush: Float32Array;
  neuronsPush: Float32Array;
  /** T × L × H. */
  headPush: Float32Array;
  /** T × MOVERS: the neurons that moved the score most, and by how much. */
  movers: Uint32Array;
  moverPush: Float32Array;
  /** The group held off during this run. */
  off: number | null;
}

export interface UploadedFile { file: File; path: string }

export type ModelSource = { kind: 'repo'; repoId: string } | { kind: 'files'; files: UploadedFile[] };

export type EffectTarget = { group: number } | { neuron: number };

export type WorkerInMessage =
  | { type: 'load'; source: ModelSource; atlas?: Pick<Atlas, 'baseline' | 'group' | 'tokens' | 'groups' | 'tops'> }
  | { type: 'read'; id: number; text: string; off: number | null }
  | { type: 'explain'; neuron: number }
  | { type: 'effect'; target: EffectTarget };

export type WorkerOutMessage =
  | { type: 'progress'; detail: string; progress: number }
  | { type: 'atlas'; atlas: Atlas }
  | { type: 'ready'; backend: 'webgpu' | 'cpu' }
  | { type: 'trace'; id: number; trace: Trace }
  | { type: 'read-error'; id: number; error: string }
  | { type: 'explanation'; neuron: number; explanation: Explanation }
  | { type: 'effect'; target: EffectTarget; effect: Effect }
  | { type: 'error'; error: string };
