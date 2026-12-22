import type { Family } from './corpus';

export type Rgb = [number, number, number];

/** One hue per kind of trigger, used for beads, labels and highlights alike. */
export const FAMILIES: Record<Family, { name: string; hex: string }> = {
  symbols: { name: 'Punctuation and code', hex: '#ff7d5c' },
  numbers: { name: 'Numbers and time', hex: '#ffc744' },
  names: { name: 'Names and places', hex: '#4fd6a8' },
  grammar: { name: 'Grammar', hex: '#79a8ff' },
  words: { name: 'Word shapes', hex: '#c792ff' },
  mood: { name: 'Tone and topic', hex: '#ff86b8' },
  unclear: { name: 'Unexplained', hex: '#8d8296' },
};

export const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as Rgb;
