export type Rgb = [number, number, number];

/** Three colours, each with one meaning: above zero, below zero, and part of the chosen group. */
export const UP = '#ffb14a';
export const DOWN = '#5b9dff';
export const GROUP = '#63e6a4';

export const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as Rgb;
