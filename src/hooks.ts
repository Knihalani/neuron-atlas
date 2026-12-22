import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { conceptReader } from './ml/analyze';
import { useAtlas } from './store';
import type { Atlas } from './types';

function useMedia(query: string): boolean {
  const media = useMemo(() => window.matchMedia(query), [query]);
  return useSyncExternalStore((notify) => {
    media.addEventListener('change', notify);
    return () => media.removeEventListener('change', notify);
  }, () => media.matches);
}

export const useDark = () => useMedia('(prefers-color-scheme: dark)');
export const useStill = () => useMedia('(prefers-reduced-motion: reduce)');

export function useSize<T extends HTMLElement>(): [(node: T | null) => void, { width: number; height: number }] {
  const [node, setNode] = useState<T | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width: Math.round(width), height: Math.round(height) });
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [node]);
  return [setNode, size];
}

/** The typed sentence's responses up to the chosen token, or null when no sentence is active. */
export function useTokenResponses(atlas: Atlas): Float32Array | null {
  const reading = useAtlas((s) => s.reading);
  const token = useAtlas((s) => s.token);
  return useMemo(
    () => reading && reading.responses.subarray(token * atlas.neuronCount, (token + 1) * atlas.neuronCount),
    [reading, token, atlas],
  );
}

/**
 * The number each pillar or square shows: the live response while a sentence is
 * being read, else the chosen concept, else each neuron's own clearest concept.
 */
export function useNeuronValues(atlas: Atlas): Float32Array {
  const responses = useTokenResponses(atlas);
  const concept = useAtlas((s) => s.concept);
  const lens = useAtlas((s) => s.lens);
  return useMemo(() => {
    if (responses) return responses;
    const width = atlas.concepts.length;
    // Pairs that disagree say nothing reliable, so those stay grey and sit between the two colours.
    if (concept === null) return atlas.score.map((score, n) => (atlas.consistent[n] ? score : score * 1e-3));
    if (lens === 'response') return atlas.score.map((_, n) => atlas.scores[n * width + concept]);
    let most = 0;
    for (let n = 0; n < atlas.neuronCount; n++) most = Math.max(most, Math.abs(atlas.contributions[n * width + concept]));
    // A few neurons supply most of a concept. The root keeps the smaller ones visible beside them.
    return atlas.score.map((_, n) => {
      const share = atlas.contributions[n * width + concept] / (most || 1);
      return Math.sign(share) * Math.sqrt(Math.abs(share)) * 6;
    });
  }, [atlas, responses, concept, lens]);
}

/** tokens × concepts for the typed sentence. */
export function useConceptReadings(atlas: Atlas): Float32Array[] | null {
  const reading = useAtlas((s) => s.reading);
  const reader = useMemo(() => conceptReader(atlas), [atlas]);
  return useMemo(
    () => reading && reading.tokens.map((_, t) => reader(reading.responses, t * atlas.neuronCount)),
    [reading, reader, atlas],
  );
}
