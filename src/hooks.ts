import { useMemo, useSyncExternalStore } from 'react';
import { peak } from './ml/analyze';
import type { Atlas } from './types';

function useMedia(query: string): boolean {
  const media = useMemo(() => window.matchMedia(query), [query]);
  return useSyncExternalStore((notify) => {
    media.addEventListener('change', notify);
    return () => media.removeEventListener('change', notify);
  }, () => media.matches);
}

export const useStill = () => useMedia('(prefers-reduced-motion: reduce)');
export const useNarrow = () => useMedia('(max-width: 820px)');

/** How much of a trait each group's neurons supply, and the neurons that supply most. */
export function useTrait(atlas: Atlas, trait: number | null) {
  return useMemo(() => {
    if (trait === null) return null;
    const width = atlas.concepts.length;
    const share = (n: number) => atlas.contributions[n * width + trait];
    const groups = atlas.groups.map((group) => ({ group, share: 0 }));
    const order = Array.from({ length: atlas.neuronCount }, (_, n) => n);
    for (const n of order) groups[atlas.group[n]].share += share(n);
    order.sort((a, b) => share(b) - share(a));
    const most = Math.abs(share(order[0])) || 1;
    return {
      groups: groups.sort((a, b) => b.share - a.share),
      neurons: order.slice(0, 8).map((neuron) => ({ neuron, share: share(neuron) })),
      // A few neurons supply most of a trait. The root keeps the smaller ones visible beside them.
      levels: Float32Array.from({ length: atlas.neuronCount }, (_, n) => Math.sqrt(Math.max(0, share(n)) / most)),
    };
  }, [atlas.group, trait]);
}

/** How brightly a group should glow for its level, so only words that really set it off light it. */
export const glow = (level: number) => Math.max(0, Math.min(1, (level - 0.22) / 0.5));

/** The group's level at a token of the test text, where 1 is its strongest. */
export const heatLevel = (atlas: Atlas, group: number, token: number) => {
  const { heat } = atlas.groups[group];
  return heat[token] / peak(heat);
};

/** Drops words that differ only in case or spacing. */
export const distinct = (words: string[]) => words.filter((word, i) => words.findIndex((other) => other.trim().toLowerCase() === word.trim().toLowerCase()) === i);

/** Whether a token carries on the word before it. */
export const isPiece = (word: string) => /^[\p{L}\p{N}\p{P}\p{S}]/u.test(word);

/** Makes a token readable on its own: spaces trimmed, line breaks named. */
export function visible(word: string): string {
  if (/^\s*\n/.test(word)) return 'new line';
  return word.trim() || 'space';
}
