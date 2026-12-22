export type Architecture = 'gpt2' | 'gpt-neox';

export interface TensorData {
  shape: number[];
  data: Float32Array;
}

export interface ModelSpec {
  architecture: Architecture;
  name: string;
  parameterCount: number;
  hiddenSize: number;
  layerCount: number;
  intermediateSize: number;
  headCount: number;
  headDim: number;
  vocabSize: number;
  maxSequence: number;
  rotaryDim?: number;
  parallelResidual?: boolean;
  activation: 'gelu-new' | 'gelu';
  layerNormEps: number;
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
  norms: Float32Array;
  outputRank: Float32Array;
  baseline: { mean: Float32Array; sd: Float32Array };
  backend: 'webgpu' | 'cpu' | 'example';
  warnings: string[];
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
  | { type: 'read'; id: number; text: string };

export interface UploadedFile {
  path: string;
  file: File;
}

export type WorkerOutMessage =
  | { type: 'progress'; detail: string; progress: number }
  | { type: 'atlas'; atlas: Atlas }
  | { type: 'ready'; backend: 'webgpu' | 'cpu' }
  | { type: 'reading'; id: number; reading: Reading }
  | { type: 'read-error'; id: number; error: string }
  | { type: 'error'; error: string };
