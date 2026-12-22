import { useMemo, useSyncExternalStore } from 'react';
import { peak } from './ml/analyze';
import { MOVERS } from './ml/trace';
import type { Atlas, Trace } from './types';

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
    return {
      groups: groups.sort((a, b) => b.share - a.share),
      neurons: order.slice(0, 8).map((neuron) => ({ neuron, share: share(neuron) })),
      values: scaled(Float32Array.from({ length: atlas.neuronCount }, (_, n) => share(n))),
    };
  }, [atlas.group, trait]);
}

/** Fits signed values into −1 to 1. The root keeps small ones visible beside a few very large ones. */
export function scaled(values: Float32Array): Float32Array {
  const most = values.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-9);
  return values.map((value) => Math.sign(value) * Math.sqrt(Math.abs(value) / most));
}

/** The activation drawn at full height: only one neuron in 500 goes past it. The first token is an outlier in every model. */
export function fullScale(trace: Trace): number {
  const neurons = trace.activations.length / trace.tokens.length;
  const sample: number[] = [];
  for (let i = neurons; i < trace.activations.length; i += 7) sample.push(Math.abs(trace.activations[i]));
  if (!sample.length) return 1;
  return sample.sort((a, b) => a - b)[Math.floor(sample.length * 0.998)] || 1;
}

/** What one neuron added to the guess's score, or null if it was too little to be listed. */
export function pushOf(trace: Trace, token: number, neuron: number): number | null {
  const at = trace.movers.subarray(token * MOVERS, (token + 1) * MOVERS).indexOf(neuron);
  return at < 0 ? null : trace.moverPush[token * MOVERS + at];
}

/** The tokens a head reads most at a token, strongest first. */
export function looksAt(trace: Trace, head: number, token: number): Array<{ token: number; share: number }> {
  const T = trace.tokens.length;
  const at = (head * T + token) * T;
  return Array.from({ length: token + 1 }, (_, s) => ({ token: s, share: trace.attention[at + s] / 255 })).sort((a, b) => b.share - a.share);
}

/** How strongly to mark a word for a group's level there, so only words that really set it off show. */
export const mark = (level: number) => Math.max(0, Math.min(1, (level - 0.22) / 0.5));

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

/** A push in points, with its sign. */
export function points(value: number): string {
  const size = Math.abs(value).toFixed(1);
  return size === '0.0' ? size : `${value < 0 ? '−' : '+'}${size}`;
}
