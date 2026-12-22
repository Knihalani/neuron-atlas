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

/** tokens × concepts for the typed sentence. */
export function useConceptReadings(atlas: Atlas): Float32Array[] | null {
  const reading = useAtlas((s) => s.reading);
  const reader = useMemo(() => conceptReader(atlas), [atlas]);
  return useMemo(
    () => reading && reading.tokens.map((_, t) => reader(reading.responses, t * atlas.neuronCount)),
    [reading, reader, atlas],
  );
}
