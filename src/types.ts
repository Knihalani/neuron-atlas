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
  hue: number;
}

export interface NeuronRecord {
  index: number;
  layer: number;
  unit: number;
  label: string;
  cluster: number;
  confidence: number;
  importance: number;
  specificity: number;
  causalScore: number;
  position: [number, number, number];
  architecturePosition: [number, number, number];
  profile: Float32Array;
  topFeatures: Array<{ feature: string; score: number }>;
  topProbes: Array<{ probe: string; activation: number; feature: string }>;
}

export interface ClusterRecord {
  id: number;
  label: string;
  size: number;
  hue: number;
  center: [number, number, number];
  topFeatures: Array<{ feature: string; score: number }>;
}

export interface AnalysisResult {
  model: ModelSpec;
  neurons: NeuronRecord[];
  clusters: ClusterRecord[];
  features: FeatureSpec[];
  probeCount: number;
  elapsedMs: number;
  backend: 'webgpu' | 'cpu';
  warnings: string[];
}

export type WorkerInMessage =
  | {
      type: 'analyze-files';
      files: UploadedFile[];
      maxSequence?: number;
      probeLimit?: number;
    }
  | {
      type: 'analyze-repo';
      repoId: string;
      maxSequence?: number;
      probeLimit?: number;
    };

export interface UploadedFile {
  path: string;
  file: File;
}

export type WorkerOutMessage =
  | {
      type: 'progress';
      stage: string;
      detail: string;
      progress: number;
    }
  | {
      type: 'result';
      result: AnalysisResult;
    }
  | {
      type: 'error';
      error: string;
    };
