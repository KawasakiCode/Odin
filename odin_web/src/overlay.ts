/**
 * Canvas overlay drawn on the photo: resting landmark dots, and for the focused
 * feature either its measurement lines (+ angle arcs and the value) or the
 * outlined regions it sampled. Everything is sized in `u` = canvas pixels per
 * CSS pixel, so strokes look the same whatever the photo's resolution.
 * `t` (0..1) is the reveal progress: lines draw in, labels and dots fade after.
 */
import { toneColor, type Tone } from './format'
import type { ContribItem, RatioAngle } from './types'

type Pt = number[]

const FONT = `Inter, "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, Roboto, sans-serif`
const MINT = 'rgba(110, 240, 190, 1)'

const clamp01 = (v: number) => Math.max(0, Math.min(1, v))
const ease = (v: number) => 1 - (1 - clamp01(v)) ** 3
const lerp = (a: Pt, b: Pt, k: number): Pt => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]

/** Resting state: the landmarks the model reads, as small glowing dots. */
export function drawDots(ctx: CanvasRenderingContext2D, pts: Pt[], u: number) {
  const r = 2.1 * u
  ctx.save()
  ctx.shadowColor = 'rgba(0, 230, 150, 0.85)'
  ctx.shadowBlur = 6 * u
  ctx.fillStyle = MINT
  for (const p of pts) {
    ctx.beginPath()
    ctx.arc(p[0], p[1], r, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.shadowBlur = 0
  ctx.lineWidth = 0.8 * u
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)'
  for (const p of pts) {
    ctx.beginPath()
    ctx.arc(p[0], p[1], r, 0, Math.PI * 2)
    ctx.stroke()
  }
  ctx.restore()
}

/** Focus state: dim + vignette the photo, then draw the feature's geometry. */
export function drawFocus(
  ctx: CanvasRenderingContext2D, item: ContribItem, tone: Tone, valueLabel: string | null,
  u: number, t: number,
) {
  const { width: W, height: H } = ctx.canvas
  const k = ease(t / 0.5)
  ctx.save()
  ctx.fillStyle = `rgba(5, 7, 10, ${0.38 * k})`
  ctx.fillRect(0, 0, W, H)
  const vg = ctx.createRadialGradient(W / 2, H * 0.45, Math.min(W, H) * 0.28, W / 2, H * 0.45, Math.hypot(W, H) * 0.62)
  vg.addColorStop(0, 'rgba(0, 0, 0, 0)')
  vg.addColorStop(1, `rgba(0, 0, 0, ${0.55 * k})`)
  ctx.fillStyle = vg
  ctx.fillRect(0, 0, W, H)
  ctx.restore()

  if (item.polygons.length) drawRegions(ctx, item.polygons, tone, u, t)
  else if (item.lines.length) drawMeasure(ctx, item, tone, valueLabel, u, t)
}

// ---------------------------------------------------------------- lines

function drawMeasure(
  ctx: CanvasRenderingContext2D, item: ContribItem, tone: Tone, valueLabel: string | null,
  u: number, t: number,
) {
  const grow = ease(t / 0.7)
  const late = ease((t - 0.5) / 0.5)
  const segs = item.lines.filter((s) => s.length >= 2)
  ctx.save()
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'

  // dashed horizontal reference for angle ratios, under everything
  if (item.angles.length) {
    ctx.save()
    ctx.setLineDash([3 * u, 4 * u])
    ctx.lineWidth = 1 * u
    ctx.strokeStyle = `rgba(255, 255, 255, ${0.5 * late})`
    for (const a of item.angles) {
      ctx.beginPath()
      ctx.moveTo(a.vertex[0], a.vertex[1])
      ctx.lineTo(a.p2[0], a.p2[1])
      ctx.stroke()
    }
    ctx.restore()
  }

  // the measured segments, growing from their first point
  const grown = segs.map((s) => (s.length === 2 ? [s[0], lerp(s[0], s[1], grow)] : s))
  const path = () => {
    ctx.beginPath()
    for (const s of grown) s.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])))
  }
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.32)'          // soft underlay for bright skin
  ctx.lineWidth = 3.4 * u
  path()
  ctx.stroke()
  ctx.shadowColor = toneColor(tone, 0.85)
  ctx.shadowBlur = 7 * u
  ctx.strokeStyle = toneColor(tone, 0.97, 0.18)
  ctx.lineWidth = 1.5 * u
  path()
  ctx.stroke()

  // caliper ticks at both ends
  if (late > 0) {
    ctx.shadowBlur = 4 * u
    ctx.strokeStyle = toneColor(tone, late, 0.18)
    ctx.lineWidth = 1.3 * u
    ctx.beginPath()
    for (const s of segs) {
      const a = s[0], b = s[s.length - 1]
      const len = Math.hypot(b[0] - a[0], b[1] - a[1])
      if (len < 1) continue
      const nx = (-(b[1] - a[1]) / len) * 4.5 * u
      const ny = ((b[0] - a[0]) / len) * 4.5 * u
      for (const p of [a, b]) {
        ctx.moveTo(p[0] - nx, p[1] - ny)
        ctx.lineTo(p[0] + nx, p[1] + ny)
      }
    }
    ctx.stroke()
  }
  ctx.restore()

  if (late <= 0) return
  for (const a of item.angles) drawArc(ctx, a, tone, u, late)
  if (!item.angles.length && valueLabel && segs.length) {
    const spot = labelSpot(segs[0], u)
    drawValue(ctx, valueLabel, spot.x, spot.y, spot.align, tone, u, late)
  }
}

/** Arc between a measured line and its horizontal reference, plus the degrees. */
function drawArc(ctx: CanvasRenderingContext2D, a: RatioAngle, tone: Tone, u: number, alpha: number) {
  const [vx, vy] = a.vertex
  const a1 = Math.atan2(a.p1[1] - vy, a.p1[0] - vx)
  const a2 = Math.atan2(a.p2[1] - vy, a.p2[0] - vx)
  let diff = a2 - a1
  while (diff > Math.PI) diff -= 2 * Math.PI
  while (diff < -Math.PI) diff += 2 * Math.PI
  const r = 22 * u
  ctx.save()
  ctx.lineCap = 'round'
  ctx.shadowColor = toneColor(tone, 0.8)
  ctx.shadowBlur = 5 * u
  ctx.lineWidth = 1.3 * u
  ctx.strokeStyle = toneColor(tone, alpha, 0.18)
  ctx.beginPath()
  ctx.arc(vx, vy, r, a1, a1 + diff, diff < 0)
  ctx.stroke()
  ctx.restore()
  if (a.deg != null) {
    // Just past the arc's end on the reference line, on the side away from the
    // measured line, so the number never sits on either line.
    const dir = Math.sign(a.p2[0] - vx) || 1
    const away = a.p1[1] > vy ? -1 : 1
    drawValue(ctx, `${a.deg}°`, vx + dir * (r + 3 * u), vy + away * 12 * u,
      dir > 0 ? 'left' : 'right', tone, u, alpha)
  }
}

/** Beside a segment's midpoint: to the right of vertical-ish lines, above horizontal ones. */
function labelSpot(seg: Pt[], u: number): { x: number; y: number; align: CanvasTextAlign } {
  const a = seg[0], b = seg[seg.length - 1]
  const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2
  if (Math.abs(b[1] - a[1]) > Math.abs(b[0] - a[0])) return { x: mx + 11 * u, y: my, align: 'left' }
  return { x: mx, y: my - 15 * u, align: 'center' }
}

/** "1.62x" / "6.3mm": the number, with a smaller unit, soft shadow, kept inside the photo. */
function drawValue(
  ctx: CanvasRenderingContext2D, text: string, x: number, y: number, align: CanvasTextAlign,
  tone: Tone, u: number, alpha: number,
) {
  const m = /^(.*?)(mm|[x°%]?)$/.exec(text)!
  const [num, unit] = [m[1], m[2]]
  const big = `500 ${14 * u}px ${FONT}`
  const small = `500 ${10.5 * u}px ${FONT}`
  ctx.save()
  ctx.font = big
  const wNum = ctx.measureText(num).width
  ctx.font = small
  const wUnit = unit ? ctx.measureText(unit).width + 1.5 * u : 0
  const w = wNum + wUnit
  let left = align === 'left' ? x : align === 'right' ? x - w : x - w / 2
  const pad = 6 * u
  left = Math.max(pad, Math.min(ctx.canvas.width - pad - w, left))
  const cy = Math.max(pad + 8 * u, Math.min(ctx.canvas.height - pad - 8 * u, y))

  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
  ctx.shadowColor = 'rgba(0, 0, 0, 0.85)'
  ctx.shadowBlur = 7 * u
  ctx.fillStyle = toneColor(tone, alpha, 0.12)
  const base = cy + 5 * u
  ctx.font = big
  ctx.fillText(num, left, base)
  if (unit) {
    ctx.font = small
    ctx.fillText(unit, left + wNum + 1.5 * u, base)
  }
  ctx.restore()
}

// ---------------------------------------------------------------- regions

/** Closed path with rounded corners: quadratic curves through edge midpoints. */
function smoothPath(ctx: CanvasRenderingContext2D, pts: Pt[]) {
  const n = pts.length
  ctx.beginPath()
  if (n < 3) {
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])))
    ctx.closePath()
    return
  }
  const mid = (i: number) => lerp(pts[i % n], pts[(i + 1) % n], 0.5)
  const start = mid(n - 1)
  ctx.moveTo(start[0], start[1])
  for (let i = 0; i < n; i++) {
    const m = mid(i)
    ctx.quadraticCurveTo(pts[i][0], pts[i][1], m[0], m[1])
  }
  ctx.closePath()
}

function area(pts: Pt[]) {
  let s = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) s += (pts[j][0] + pts[i][0]) * (pts[j][1] - pts[i][1])
  return Math.abs(s / 2)
}

function inside(p: Pt, pts: Pt[]) {
  let c = false
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j]
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) c = !c
  }
  return c
}

/** Small deterministic PRNG so the sparkles don't jump between frames. */
function rng(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let r = Math.imul(s ^ (s >>> 15), 1 | s)
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296
  }
}

function drawRegions(ctx: CanvasRenderingContext2D, polys: Pt[][], tone: Tone, u: number, t: number) {
  const k = ease(t / 0.6)
  ctx.save()
  ctx.lineJoin = 'round'
  polys.forEach((poly, pi) => {
    if (poly.length < 3) return
    smoothPath(ctx, poly)
    ctx.fillStyle = toneColor(tone, 0.16 * k, 0.3)
    ctx.fill()
    // glow: a wide soft pass, then a crisp light one
    ctx.shadowColor = toneColor(tone, 0.9 * k)
    ctx.shadowBlur = 12 * u
    ctx.strokeStyle = toneColor(tone, 0.55 * k, 0.4)
    ctx.lineWidth = 3 * u
    ctx.stroke()
    ctx.shadowBlur = 4 * u
    ctx.strokeStyle = toneColor(tone, 0.95 * k, 0.5)
    ctx.lineWidth = 1.4 * u
    ctx.stroke()
    ctx.shadowBlur = 0

    // sparkles scattered inside, appearing one after another
    const a = area(poly)
    const n = a < 600 * u * u ? 0 : Math.min(34, Math.round(a / (240 * u * u)))
    if (!n) return
    const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1])
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const rand = rng(pi * 7919 + 17)
    ctx.save()
    smoothPath(ctx, poly)
    ctx.clip()
    for (let j = 0; j < n; j++) {
      let p: Pt | null = null
      for (let tries = 0; tries < 24 && !p; tries++) {
        const q = [x0 + rand() * (x1 - x0), y0 + rand() * (y1 - y0)]
        if (inside(q, poly)) p = q
      }
      const r = (0.55 + rand() * 0.95) * u
      const bright = 0.35 + rand() * 0.6
      const show = ease((t - 0.25 - (0.45 * j) / n) / 0.25)
      if (!p || show <= 0) continue
      ctx.shadowColor = 'rgba(255, 255, 255, 0.9)'
      ctx.shadowBlur = r > 1.1 * u ? 4 * u : 0
      ctx.fillStyle = `rgba(255, 252, 244, ${bright * show})`
      ctx.beginPath()
      ctx.arc(p[0], p[1], r, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.restore()
  })
  ctx.restore()
}
