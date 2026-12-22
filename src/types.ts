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
  target?: string;
  hint: string;
}

export interface FeatureSpec {
  id: string;
  label: string;
  description: string;
}

/** Everything measured about one model. Arrays are indexed by neuron: `layer * intermediateSize + unit`. */
export interface Atlas {
  model: ModelSpec;
  neuronCount: number;
  probes: Probe[];
  pairs: Array<{ concept: number; withConcept: number; without: number }>;
  concepts: FeatureSpec[];
  /** neurons × probes, in standard deviations from the neuron's own average. */
  responses: Float32Array;
  /** neurons × concepts: response with the concept minus response without it. */
  scores: Float32Array;
  /** The concept each neuron separates most strongly, and by how much. */
  concept: Uint8Array;
  score: Float32Array;
  /** 1 when every sentence pair for that concept clearly moves the neuron the same way. */
  consistent: Uint8Array;
  /** neurons × concepts: share of the model's own separation of the concept that this neuron supplies. */
  contributions: Float32Array;
  cluster: Uint8Array;
  clusters: ClusterRecord[];
  norms: Float32Array;
  outputRank: Float32Array;
  baseline: { mean: Float32Array; sd: Float32Array };
  backend: 'webgpu' | 'cpu' | 'example';
  warnings: string[];
}

/** Neurons that respond to all sixteen concepts in the same pattern. */
export interface ClusterRecord {
  id: number;
  label: string;
  size: number;
  /** Mean score on each concept. */
  profile: Float32Array;
  /** Holds the neurons no test sentence changed. */
  silent: boolean;
}

/** What one neuron's own weights say about it. */
export interface Explanation {
  /** Words it makes the model more, or less, likely to say next. */
  promotes: string[];
  suppresses: string[];
  /** Later neurons listening for what this one writes, and earlier ones writing what it listens for. Weight is a cosine. */
  feeds: Array<{ neuron: number; weight: number }>;
  fedBy: Array<{ neuron: number; weight: number }>;
}

/** The model's response to a sentence the reader typed, at every token. */
export interface Reading {
  text: string;
  tokens: string[];
  /** tokens × neurons, in the same units as `Atlas.responses`. */
  responses: Float32Array;
}

export type ModelSource =
  | { kind: 'repo'; repoId: string }
  | { kind: 'files'; files: UploadedFile[] };

export type WorkerInMessage =
  | {
      type: 'load';
      source: ModelSource;
      /** When the atlas is already known, only the engine is started. */
      baseline?: { mean: Float32Array; sd: Float32Array };
    }
  | { type: 'read'; id: number; text: string }
  | { type: 'explain'; neuron: number };

export interface UploadedFile {
  path: string;
  file: File;
}

export type WorkerOutMessage =
  | { type: 'progress'; detail: string; progress: number }
  | { type: 'atlas'; atlas: Atlas }
  | { type: 'ready'; backend: 'webgpu' | 'cpu' }
  | { type: 'reading'; id: number; reading: Reading }
  | { type: 'explanation'; neuron: number; explanation: Explanation }
  | { type: 'read-error'; id: number; error: string }
  | { type: 'error'; error: string };
