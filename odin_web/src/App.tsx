import { useEffect, useRef, useState } from 'react'
import { analyze, getLandmarker } from './api'
import { fmtIdeal, fmtSigned, fmtValue, kindTag, statusText, toneOf } from './format'
import { drawDots, drawFocus } from './overlay'
import { SAMPLES } from './samples'
import type { AnalyzeResult, Averageness, ContribItem } from './types'

type Sex = 'male' | 'female'

const fmtScore = (v: number | null) => (v == null ? '—' : v.toFixed(1))
const hasGeometry = (r: ContribItem | undefined) => !!(r && (r.lines.length || r.polygons.length))

const Chevron = () => (
  <svg className="rr-chev" viewBox="0 0 12 12" aria-hidden="true">
    <path d="M4.5 2.5 8 6l-3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.5"
          strokeLinecap="round" strokeLinejoin="round" />
  </svg>
)

// Caption over the bottom of the photo for the focused feature.
function FocusCard({ item, sex }: { item: ContribItem; sex: string }) {
  const tone = toneOf(item)
  const tag = kindTag(item)
  const ideal = fmtIdeal(item.key, item.ideal)
  return (
    <div className="focus-card" data-tone={tone}>
      <div className="fc-text">
        {tag && <span className="fc-tag">{tag}</span>}
        <div className="fc-title">{item.label}</div>
        <div className="fc-sub">
          <span className="fc-dot" />
          {statusText(item)}
          {ideal && <span className="fc-ideal"> · ideal ({sex}) {ideal}</span>}
        </div>
      </div>
      <div className="fc-score">
        <div className="fc-num" data-sign={item.contribution >= 0 ? 'pos' : 'neg'}>
          {fmtSigned(item.contribution)}
        </div>
        <div className="fc-cap">score impact</div>
      </div>
    </div>
  )
}

// Bell curve of shape typicality (averageness z-score) with a marker at the face.
function BellCurve({ a }: { a: Averageness }) {
  const W = 240, H = 66, pad = 8, base = H - 10, peak = base - 8
  const zToX = (z: number) => pad + ((z + 3.2) / 6.4) * (W - 2 * pad)
  const yAt = (z: number) => base - Math.exp(-(z * z) / 2) * peak
  const pts: string[] = []
  for (let z = -3.2; z <= 3.201; z += 0.2) pts.push(`${zToX(z).toFixed(1)},${yAt(z).toFixed(1)}`)
  const zc = Math.max(-3.2, Math.min(3.2, a.z))
  const mx = zToX(zc)
  return (
    <div className="bell-card">
      <div className="bell-head">
        <span className="bell-title">Shape typicality</span>
        <span className="bell-cat">{a.category}</span>
      </div>
      <svg className="bell-svg" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        {[-2, -1, 1, 2].map((z) => (
          <line key={z} x1={zToX(z)} y1={12} x2={zToX(z)} y2={base}
                stroke="var(--border)" strokeWidth="1" strokeDasharray="2 3" />
        ))}
        <line x1={pad} y1={base} x2={W - pad} y2={base} stroke="var(--border)" strokeWidth="1" />
        <path d={'M' + pts.join(' L')} fill="none" stroke="var(--muted)" strokeWidth="1.5" />
        <line x1={mx} y1={yAt(zc)} x2={mx} y2={base} stroke="var(--accent)" strokeWidth="2" />
        <circle cx={mx} cy={yAt(zc)} r="3.5" fill="var(--accent)" />
      </svg>
      <div className="bell-foot">more distinct than {a.percentile}% of faces</div>
      <div className="bell-note">
        How usual vs. distinctive your shape is — not an attractiveness rating.
      </div>
    </div>
  )
}

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [imageUrl, setImageUrl] = useState<string | null>(null)
  const [sex, setSex] = useState<Sex>('male')
  const [result, setResult] = useState<AnalyzeResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showLandmarks, setShowLandmarks] = useState(true)
  const [hovered, setHovered] = useState<string | null>(null)
  // clicked row: keeps its overlay up after the mouse leaves (and works on touch)
  const [pinned, setPinned] = useState<string | null>(null)
  const [viewport, setViewport] = useState(0)

  const canvasRef = useRef<HTMLCanvasElement>(null)
  const imgElRef = useRef<HTMLImageElement | null>(null)
  const loadedUrlRef = useRef<string | null>(null)
  const shownRef = useRef<string | null>(null)   // overlay already fully revealed

  const activeKey = hovered ?? pinned
  const activeItem = result && activeKey ? result.contribs.find((r) => r.key === activeKey) : undefined

  // Overlay strokes are sized in CSS pixels, so redraw when the photo is resized.
  useEffect(() => {
    const onResize = () => setViewport(window.innerWidth * 10000 + window.innerHeight)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  // Start fetching the MediaPipe runtime + landmark model right away so the
  // first Analyze click doesn't wait on a ~10 MB download.
  useEffect(() => {
    getLandmarker().catch(() => { /* surfaced again on Analyze */ })
  }, [])

  function loadFile(picked: File) {
    setFile(picked)
    setResult(null)
    setError(null)
    setHovered(null)
    setPinned(null)
    setImageUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(picked)
    })
  }

  function onPick(e: React.ChangeEvent<HTMLInputElement>) {
    const picked = e.target.files?.[0]
    if (picked) loadFile(picked)
  }

  // A sample loads, picks its model and analyzes in one click.
  async function onSample(s: (typeof SAMPLES)[number]) {
    try {
      const blob = await (await fetch(`${import.meta.env.BASE_URL}samples/${s.file}`)).blob()
      const picked = new File([blob], s.file, { type: blob.type })
      loadFile(picked)
      setSex(s.sex)
      await onAnalyze(picked, s.sex)
    } catch (err) {
      setError((err as Error).message)
    }
  }

  async function onAnalyze(f: File | null = file, s: Sex = sex) {
    if (!f) return
    setLoading(true)
    setError(null)
    setPinned(null)
    try {
      setResult(await analyze(f, s))
    } catch (err) {
      setError((err as Error).message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  // Draw the photo + overlay. The image element is cached so that hovering a
  // ratio (which only changes the overlay) doesn't reload the image and flicker.
  useEffect(() => {
    if (!imageUrl) return
    const canvas = canvasRef.current
    if (!canvas) return

    const item = showLandmarks && hasGeometry(activeItem) ? activeItem : undefined
    const value = item && item.value !== null ? fmtValue(item.key, item.value) : null

    const paint = (img: HTMLImageElement, t: number) => {
      if (canvas.width !== img.naturalWidth || canvas.height !== img.naturalHeight) {
        canvas.width = img.naturalWidth
        canvas.height = img.naturalHeight
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      ctx.drawImage(img, 0, 0)
      if (!result || !showLandmarks) return
      // canvas pixels per CSS pixel, so overlay strokes keep a constant on-screen size
      const shown = canvas.getBoundingClientRect().width
      const u = shown ? canvas.width / shown : 1

      if (item) {
        drawFocus(ctx, item, toneOf(item), value, u, t)
        return
      }
      // Resting view: the landmarks the model reads, with the detected forehead point.
      const used = new Set<number>()
      result.contribs.forEach((r) => r.landmarks.forEach((i) => used.add(i)))
      const pts: number[][] = []
      for (const i of used) {
        const p = i === 10 ? result.forehead ?? result.landmarks[10] : result.landmarks[i]
        if (p) pts.push(p)
      }
      drawDots(ctx, pts, u)
    }

    // Reveal a newly focused feature (lines draw in, labels fade); anything
    // else - resizes, the resting view - paints straight at its final state.
    const revealKey = item ? `${imageUrl}|${item.key}` : null
    let raf = 0
    const run = (img: HTMLImageElement) => {
      if (!revealKey || shownRef.current === revealKey) {
        shownRef.current = revealKey
        paint(img, 1)
        return
      }
      let start = 0
      const step = (now: number) => {
        if (!start) start = now
        const t = Math.min(1, (now - start) / 520)
        paint(img, t)
        if (t < 1) raf = requestAnimationFrame(step)
        else shownRef.current = revealKey
      }
      raf = requestAnimationFrame(step)
    }

    const cached = imgElRef.current
    if (cached && loadedUrlRef.current === imageUrl) {
      run(cached)
    } else {
      const img = new Image()
      img.onload = () => {
        imgElRef.current = img
        loadedUrlRef.current = imageUrl
        run(img)
      }
      img.src = imageUrl
    }
    return () => cancelAnimationFrame(raf)
  }, [imageUrl, result, showLandmarks, activeItem, viewport])

  return (
    <div className="app">
      <header>
        <h1>Odin</h1>
        <span className="subtitle">Facial geometry &amp; ratio analysis</span>
      </header>

      <div className="controls">
        <label className="file-btn">
          {file ? 'Change photo' : 'Upload photo'}
          <input type="file" accept="image/*" onChange={onPick} hidden />
        </label>

        <div className="sex-toggle">
          {(['male', 'female'] as Sex[]).map((s) => (
            <button
              key={s}
              className={sex === s ? 'active' : ''}
              onClick={() => setSex(s)}
              type="button"
            >
              {s}
            </button>
          ))}
        </div>

        <button
          className="analyze-btn"
          onClick={() => onAnalyze()}
          disabled={!file || loading}
          type="button"
        >
          {loading ? 'Analyzing…' : 'Analyze'}
        </button>

        <label className="checkbox">
          <input
            type="checkbox"
            checked={showLandmarks}
            onChange={(e) => setShowLandmarks(e.target.checked)}
          />
          Show landmarks
        </label>
      </div>

      <div className="samples">
        <span className="samples-label">No photo? Try a sample:</span>
        {SAMPLES.map((s) => (
          <button key={s.file} type="button" className="sample" disabled={loading}
                  onClick={() => onSample(s)} title={`Analyze this ${s.sex} sample`}>
            <img src={`${import.meta.env.BASE_URL}samples/${s.file}`} alt={`AI-generated ${s.sex} face`} />
          </button>
        ))}
        <span className="samples-note">
          AI-generated faces (StyleGAN) — these people don't exist. Best results come from a
          front-facing photo with a neutral expression, like these.
        </span>
      </div>

      {error && <div className="error">{error}</div>}

      <div className="layout">
        <div className="canvas-pane">
          {imageUrl ? (
            <div className="stage">
              <canvas ref={canvasRef} />
              {result && showLandmarks && activeItem && (
                <FocusCard key={activeItem.key} item={activeItem} sex={result.sex} />
              )}
            </div>
          ) : (
            <div className="placeholder">Upload a face photo to begin</div>
          )}
        </div>

        <aside className="results">
          {result ? (
            <>
              {result.warnings?.map((w) => (
                <div key={w.text} className={`photo-warning ${w.level}`} role="status">{w.text}</div>
              ))}
              <div className="score-card">
                <div className="score-value">
                  {result.score}<span className="score-max">/10</span>
                </div>
                <div className="score-label">{result.sex} · Odin</div>
                <div className="score-scope">
                  Measures face <b>shape &amp; proportions</b> from 478 landmarks, plus a few
                  skin and colour tones — nothing else. It doesn't see hair, style, expression
                  or anything about the person, and it reflects one research dataset's raters.
                </div>
                <div className="score-split" title="Share of this score's feature contributions">
                  <div className="split-bar">
                    <span className="split-shape" style={{ width: `${result.breakdown.shape}%` }} />
                  </div>
                  <div className="split-legend">
                    <span>Shape &amp; proportions {result.breakdown.shape}%</span>
                    <span>Skin &amp; colour {result.breakdown.appearance}%</span>
                  </div>
                </div>
                {result.cnn_scores && (
                  <>
                    <div className="cnn-row">
                      <div className="cnn-chip">
                        <span className="cnn-name">AlexNet</span>
                        <span className="cnn-val">{fmtScore(result.cnn_scores.alexnet)}</span>
                      </div>
                      <div className="cnn-chip">
                        <span className="cnn-name">ResNet-18</span>
                        <span className="cnn-val">{fmtScore(result.cnn_scores.resnet18)}</span>
                      </div>
                      <div className="cnn-chip">
                        <span className="cnn-name">ResNeXt-50</span>
                        <span className="cnn-val">{fmtScore(result.cnn_scores.resnext50)}</span>
                      </div>
                    </div>
                    <div className="cnn-note">
                      SCUT-FBP5500 benchmark CNNs (~0.81 R²) · rescaled to /10
                    </div>
                  </>
                )}
              </div>

              {result.averageness && <BellCurve a={result.averageness} />}

              {result.colors.some((c) => c.hex) && (
                <div className="swatches">
                  {result.colors.map((c) => (
                    <div className="swatch" key={c.label}>
                      <span className="chip" style={{ background: c.hex ?? 'transparent' }} />
                      <span>{c.label}</span>
                      <span className="hex">{c.hex ?? '—'}</span>
                    </div>
                  ))}
                </div>
              )}

              <div className="metrics">
                <h3>What drove the result{' '}
                  <span className="hint">teal = ideal · hover or click to see it on the photo</span>
                </h3>
                <div className="ratio-list">
                  {(() => {
                    const maxAbs = Math.max(1e-9, ...result.contribs.map((c) => Math.abs(c.contribution)))
                    return result.contribs.map((r) => {
                      const pos = r.contribution >= 0
                      const ideal = fmtIdeal(r.key, r.ideal)
                      const share = (Math.abs(r.contribution) / maxAbs) * 50
                      return (
                        <div
                          key={r.key}
                          role="button"
                          tabIndex={0}
                          aria-pressed={pinned === r.key}
                          className={'ratio-row' + (activeKey === r.key ? ' hl' : '') +
                            (pinned === r.key ? ' pinned' : '')}
                          onPointerEnter={(e) => e.pointerType === 'mouse' && setHovered(r.key)}
                          onPointerLeave={() => setHovered((h) => (h === r.key ? null : h))}
                          onClick={() => setPinned((p) => (p === r.key ? null : r.key))}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault()
                              setPinned((p) => (p === r.key ? null : r.key))
                            }
                          }}
                          title={r.label + (ideal ? ` — ideal (${result.sex}): ${ideal}` : '')}
                        >
                          <div className="rr-label">
                            <span className="rr-name">{r.label}</span>
                            {r.value !== null && (
                              <span className="rr-badge" data-tone={r.bar?.status}>
                                {fmtValue(r.key, r.value)}
                              </span>
                            )}
                          </div>
                          <div className="rr-bar">
                            {r.bar ? (
                              <div className="grad-bar">
                                <span
                                  className="grad-marker"
                                  data-status={r.bar.status}
                                  style={{ left: `${(r.bar.pos * 100).toFixed(1)}%` }}
                                />
                              </div>
                            ) : (
                              <div className="impact-bar"
                                   title="No single ideal value: the bar shows how hard it pulled the score">
                                <span
                                  data-sign={pos ? 'pos' : 'neg'}
                                  style={pos ? { left: '50%', width: `${share}%` }
                                    : { right: '50%', width: `${share}%` }}
                                />
                              </div>
                            )}
                          </div>
                          <span className="rr-impact" data-sign={pos ? 'pos' : 'neg'}>
                            {fmtSigned(r.contribution)}
                          </span>
                          <Chevron />
                        </div>
                      )
                    })
                  })()}
                </div>
              </div>
            </>
          ) : (
            <div className="placeholder small">Results will appear here</div>
          )}
        </aside>
      </div>

      <footer className="disclaimer">
        Not a measure of anyone's worth or attractiveness. The score only reflects the averaged
        opinions of the ~60 raters behind the SCUT-FBP5500 research dataset — one narrow,
        culturally specific snapshot of taste.{' '}
        <a href="https://github.com/KawasakiCode/Odin" target="_blank" rel="noreferrer">
          How it works &amp; its limitations
        </a>
      </footer>
    </div>
  )
}
