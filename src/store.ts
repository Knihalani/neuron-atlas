import { create } from 'zustand';
import type { AnalysisResult, NeuronRecord, UploadedFile, WorkerOutMessage } from './types';

export type LayoutMode = 'semantic' | 'architecture';
export type AnalysisStatus = 'idle' | 'running' | 'complete' | 'error';

interface ProgressState {
  stage: string;
  detail: string;
  value: number;
}

interface AtlasState {
  status: AnalysisStatus;
  progress: ProgressState;
  result: AnalysisResult | null;
  error: string | null;
  selectedNeuron: number | null;
  hoveredNeuron: number | null;
  layoutMode: LayoutMode;
  featureFilter: string | null;
  clusterFilter: number | null;
  minImportance: number;
  pointScale: number;
  analyzeFiles: (files: UploadedFile[]) => void;
  analyzeRepo: (repoId: string) => void;
  selectNeuron: (index: number | null) => void;
  hoverNeuron: (index: number | null) => void;
  setLayoutMode: (mode: LayoutMode) => void;
  setFeatureFilter: (feature: string | null) => void;
  setClusterFilter: (cluster: number | null) => void;
  setMinImportance: (value: number) => void;
  setPointScale: (value: number) => void;
  reset: () => void;
}

let worker: Worker | null = null;

function stopWorker() {
  worker?.terminate();
  worker = null;
}

export const useAtlasStore = create<AtlasState>((set, get) => ({
  status: 'idle',
  progress: { stage: 'idle', detail: 'Drop in a safetensors model to begin', value: 0 },
  result: null,
  error: null,
  selectedNeuron: null,
  hoveredNeuron: null,
  layoutMode: 'semantic',
  featureFilter: null,
  clusterFilter: null,
  minImportance: 0,
  pointScale: 1,

  analyzeFiles(files) {
    if (!files.length) return;
    stopWorker();
    set({
      status: 'running',
      error: null,
      result: null,
      selectedNeuron: null,
      hoveredNeuron: null,
      progress: { stage: 'starting', detail: 'Preparing local files', value: 0 },
    });
    worker = new Worker(new URL('./workers/neuronWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
      const message = event.data;
      if (message.type === 'progress') {
        set({ progress: { stage: message.stage, detail: message.detail, value: message.progress } });
      } else if (message.type === 'result') {
        set({ status: 'complete', result: message.result, progress: { stage: 'done', detail: 'Analysis complete', value: 1 } });
        stopWorker();
      } else {
        set({ status: 'error', error: message.error });
        stopWorker();
      }
    };
    worker.onerror = (event) => {
      set({ status: 'error', error: event.message || 'Analysis worker failed' });
      stopWorker();
    };
    worker.postMessage({ type: 'analyze-files', files, maxSequence: 64 });
  },

  analyzeRepo(repoId) {
    const clean = repoId.trim();
    if (!clean) return;
    stopWorker();
    set({
      status: 'running',
      error: null,
      result: null,
      selectedNeuron: null,
      hoveredNeuron: null,
      progress: { stage: 'starting', detail: `Preparing ${clean}`, value: 0 },
    });
    worker = new Worker(new URL('./workers/neuronWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
      const message = event.data;
      if (message.type === 'progress') {
        set({ progress: { stage: message.stage, detail: message.detail, value: message.progress } });
      } else if (message.type === 'result') {
        set({ status: 'complete', result: message.result, progress: { stage: 'done', detail: 'Analysis complete', value: 1 } });
        stopWorker();
      } else {
        set({ status: 'error', error: message.error });
        stopWorker();
      }
    };
    worker.onerror = (event) => {
      set({ status: 'error', error: event.message || 'Analysis worker failed' });
      stopWorker();
    };
    worker.postMessage({ type: 'analyze-repo', repoId: clean, maxSequence: 64 });
  },

  selectNeuron(index) {
    set({ selectedNeuron: index });
  },
  hoverNeuron(index) {
    if (get().hoveredNeuron !== index) set({ hoveredNeuron: index });
  },
  setLayoutMode(mode) {
    set({ layoutMode: mode });
  },
  setFeatureFilter(feature) {
    set({ featureFilter: feature, clusterFilter: null });
  },
  setClusterFilter(cluster) {
    set({ clusterFilter: cluster, featureFilter: null });
  },
  setMinImportance(value) {
    set({ minImportance: value });
  },
  setPointScale(value) {
    set({ pointScale: value });
  },
  reset() {
    stopWorker();
    set({
      status: 'idle',
      progress: { stage: 'idle', detail: 'Drop in a safetensors model to begin', value: 0 },
      result: null,
      error: null,
      selectedNeuron: null,
      hoveredNeuron: null,
      featureFilter: null,
      clusterFilter: null,
      minImportance: 0,
    });
  },
}));

export function selectedNeuronRecord(result: AnalysisResult | null, index: number | null): NeuronRecord | null {
  if (!result || index === null) return null;
  return result.neurons[index] ?? null;
}
