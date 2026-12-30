/**
 * Display helpers for the ratio list and the photo overlay: units on values,
 * the colour "tone" of a feature, and its one-line status text. Presentation
 * only - nothing here feeds back into the analysis.
 */
import type { ContribItem } from './types'

export type Tone = 'good' | 'warn' | 'bad'

// Soft teal / sand / rose, shared by the CSS (--good/--warn/--bad) and the canvas.
export const TONE_RGB: Record<Tone, [number, number, number]> = {
  good: [108, 196, 173],
  warn: [226, 194, 125],
  bad: [232, 150, 140],
}

/** CSS colour for a tone; `lift` mixes it toward white (0..1). */
export function toneColor(t: Tone, alpha = 1, lift = 0): string {
  const [r, g, b] = TONE_RGB[t].map((c) => Math.round(c + (255 - c) * lift))
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

/** Ideal-range status where there is one, else whether it raised or lowered the score. */
export const toneOf = (r: Pick<ContribItem, 'bar' | 'contribution'>): Tone =>
  r.bar ? r.bar.status : r.contribution >= 0 ? 'good' : 'bad'

const ANGLE = new Set([
  'canthal_average', 'jaw_contour_deviation', 'jaw_contour_jaw_slope', 'jaw_contour_canthus_alare_slope',
])
// fractions of a whole: shown as percentages
const PERCENT = new Set([
  'width_ratio_46', 'height_ratio_36', 'upper_third', 'middle_third', 'lower_third',
  'lower_third_upper_split', 'lower_third_lower_split',
])
// deviation scores with no natural unit
const PLAIN = new Set(['symmetry', 'ear_asymmetry'])

export function fmtValue(key: string, v: number): string {
  if (ANGLE.has(key)) return `${v.toFixed(1)}°`
  if (PERCENT.has(key)) return `${(v * 100).toFixed(1)}%`
  if (PLAIN.has(key)) return v.toFixed(3)
  return `${v.toFixed(2)}x`
}

/** The ideal string in the same units as fmtValue, or null when there is none. */
export function fmtIdeal(key: string, ideal: string | null): string | null {
  if (!ideal || ideal === '—') return null
  if (PERCENT.has(key)) return ideal.replace(/\d*\.\d+/g, (n) => `${(Number(n) * 100).toFixed(1)}`) + '%'
  return ideal
}

export function statusText(r: Pick<ContribItem, 'bar' | 'contribution'>): string {
  if (r.bar) {
    return { good: 'Within ideal range', warn: 'Near ideal range', bad: 'Outside ideal range' }[r.bar.status]
  }
  return r.contribution >= 0 ? 'Raised the score' : 'Lowered the score'
}

/** What to show for a feature's value: Low / Mid / High where it has a level, else the number. */
export function displayValue(r: Pick<ContribItem, 'key' | 'value' | 'level'>): string | null {
  if (r.level) return r.level[0].toUpperCase() + r.level.slice(1)
  return r.value === null ? null : fmtValue(r.key, r.value)
}

/** Short tag for the caption card: the value, or what kind of feature it is. */
export function kindTag(r: ContribItem): string | null {
  if (r.value !== null) return displayValue(r)
  if (r.polygons.length) return 'Sampled region'
  if (r.key.startsWith('shape_pls_') || r.key === 'averageness') return 'Shape axis'
  return null
}

export const fmtSigned = (v: number, d = 2) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`
