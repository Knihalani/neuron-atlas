export type Rgb = [number, number, number];

export interface Palette {
  more: Rgb;
  less: Rgb;
  none: Rgb;
}

// Hematoxylin blue and eosin pink, the two stains of a tissue slide. They are the
// only hues in the interface and always mean the same thing: less, or more.
const LIGHT: Palette = { more: [0.827, 0.09, 0.357], less: [0.153, 0.29, 0.698], none: [0.835, 0.851, 0.882] };
const DARK: Palette = { more: [1, 0.36, 0.55], less: [0.42, 0.58, 1], none: [0.215, 0.235, 0.29] };

export const palette = (dark: boolean) => (dark ? DARK : LIGHT);

/** Responses past this many standard deviations get the full colour. */
export const FULL = 4;

export function mix(value: number, colors: Palette): Rgb {
  const amount = Math.min(1, Math.abs(value) / FULL) ** 0.85;
  const end = value >= 0 ? colors.more : colors.less;
  return [0, 1, 2].map((i) => colors.none[i] + (end[i] - colors.none[i]) * amount) as Rgb;
}

export const css = ([r, g, b]: Rgb, alpha = 1) => `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)} / ${alpha})`;

/** Neurons that barely moved during testing can jump by hundreds of σ; past 20 the exact figure means little. */
export function signed(value: number, digits = 1): string {
  const size = Math.abs(value);
  const sign = value < 0 ? '−' : '+';
  if (size > 20) return `${value < 0 ? '<' : '>'}${sign}20`;
  const text = size.toFixed(digits);
  return Number(text) === 0 ? text : sign + text;
}
