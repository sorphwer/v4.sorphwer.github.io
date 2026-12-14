/**
 * Directional ASCII stroke atlas, structure-tensor analysis, and cover/parallax
 * geometry helpers, ported from yusen-dev/living-ascii (MIT) and
 * antfu/img-auto-parallax (MIT) for zero-dependency WebGL 1 rendering.
 */

export const CELL_W = 5
export const CELL_H = 7
export const RAMP = ' .:-+=o*#@'
export const BINS = 8

const WEIGHTS = [
  [1.6, 3],
  [3.6, 6],
  [3.6, 10],
  [3.6, 14],
]

// Hand-drawn 5x7 bitmap glyphs for low-coherence cells, darkest -> brightest (rows top-down).
const G = {
  ' ': ['.....', '.....', '.....', '.....', '.....', '.....', '.....'],
  '.': ['.....', '.....', '.....', '.....', '.....', '..#..', '.....'],
  ':': ['.....', '.....', '..#..', '.....', '.....', '..#..', '.....'],
  '-': ['.....', '.....', '.....', '.###.', '.....', '.....', '.....'],
  '+': ['.....', '.....', '..#..', '.###.', '..#..', '.....', '.....'],
  '=': ['.....', '.....', '.###.', '.....', '.###.', '.....', '.....'],
  o: ['.....', '.....', '..##.', '.#..#', '.#..#', '..##.', '.....'],
  '*': ['.....', '..#..', '#.#.#', '.###.', '#.#.#', '..#..', '.....'],
  '#': ['.....', '.#.#.', '#####', '.#.#.', '#####', '.#.#.', '.....'],
  '@': ['..##.', '.#..#', '.#.##', '.#.##', '.#...', '..###', '.....'],
}

function strokeGlyph(theta, halfLen, halfThick) {
  const rows = []
  const dx = Math.cos(theta)
  const dy = Math.sin(theta)
  const cx = 1.5
  const cy = 3.5
  for (let y = 0; y < CELL_H; y++) {
    let row = ''
    for (let x = 0; x < CELL_W; x++) {
      let hit = 0
      for (let sy = 0; sy < 4; sy++) {
        for (let sx = 0; sx < 4; sx++) {
          if (x === CELL_W - 1 || y === 0) continue
          const px = x + (sx + 0.5) / 4 - cx
          const py = y + (sy + 0.5) / 4 - cy
          const along = px * dx + py * dy
          const across = Math.abs(-px * dy + py * dx)
          if (across <= halfThick && Math.abs(along) <= halfLen) hit++
        }
      }
      row += hit >= 5 ? '#' : '.'
    }
    rows.push(row)
  }
  return rows
}

function litCount(rows) {
  let count = 0
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i]
    for (let j = 0; j < row.length; j++) {
      if (row[j] === '#') count++
    }
  }
  return count
}

function fitStroke(theta, halfLen, target) {
  let best = null
  let bestCost = Infinity
  for (let hl = 0.8; hl <= 4.6; hl += 0.1) {
    for (let ht = 0.2; ht <= hl * 0.5; ht += 0.05) {
      const g = strokeGlyph(theta, hl, ht)
      const cost = Math.abs(litCount(g) - target) * 10 + Math.abs(hl - halfLen) + ht * 0.1
      if (cost < bestCost) {
        best = g
        bestCost = cost
      }
    }
  }
  return best
}

let cachedAtlas = null

/**
 * Build (and cache) the 42-glyph horizontal RGBA strip (10 density ramp + 32
 * directional strokes). R = glyph mask (0 | 255), G = quantized glyph coverage
 * across the 5x7 cell so WebGL 1 needs no non-constant uniform array indexing.
 */
export function buildAsciiAtlas() {
  if (cachedAtlas) return cachedAtlas

  const glyphs = []
  for (let i = 0; i < RAMP.length; i++) {
    glyphs.push(G[RAMP[i]].slice().reverse())
  }
  for (let w = 0; w < WEIGHTS.length; w++) {
    for (let b = 0; b < BINS; b++) {
      glyphs.push(fitStroke((b / BINS) * Math.PI, WEIGHTS[w][0], WEIGHTS[w][1]))
    }
  }

  const count = glyphs.length
  const width = CELL_W * count
  const data = new Uint8Array(width * CELL_H * 4)

  glyphs.forEach((glyph, gi) => {
    const cover = Math.round((litCount(glyph) / (CELL_W * CELL_H)) * 255)
    for (let y = 0; y < CELL_H; y++) {
      for (let x = 0; x < CELL_W; x++) {
        const offset = (y * width + gi * CELL_W + x) * 4
        data[offset] = glyph[y][x] === '#' ? 255 : 0
        data[offset + 1] = cover
        data[offset + 2] = 0
        data[offset + 3] = 255
      }
    }
  })

  cachedAtlas = { data, width, height: CELL_H, count, strokes: RAMP.length }
  return cachedAtlas
}

function blur(src, w, h, sigma) {
  const r = Math.ceil(sigma * 3)
  const k = new Float32Array(2 * r + 1)
  let sum = 0
  for (let i = -r; i <= r; i++) {
    k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma))
    sum += k[i + r]
  }
  for (let i = 0; i < k.length; i++) k[i] /= sum

  const tmp = new Float32Array(w * h)
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0
      for (let i = -r; i <= r; i++) {
        s += src[y * w + Math.min(w - 1, Math.max(0, x + i))] * k[i + r]
      }
      tmp[y * w + x] = s
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0
      for (let i = -r; i <= r; i++) {
        s += tmp[Math.min(h - 1, Math.max(0, y + i)) * w + x] * k[i + r]
      }
      out[y * w + x] = s
    }
  }
  return out
}

function normalise(arr) {
  const sorted = Float32Array.from(arr).sort()
  const lo = sorted[Math.floor(arr.length * 0.01)]
  const hi = sorted[Math.floor(arr.length * 0.99)]
  const span = Math.max(hi - lo, 1e-6)
  const out = new Float32Array(arr.length)
  for (let i = 0; i < arr.length; i++) {
    out[i] = Math.min(1, Math.max(0, (arr[i] - lo) / span))
  }
  return out
}

const directionMapCache = new Map()
const MAP_WIDTH = 320

/**
 * Derive ridge/clump luminance heights and doubled-angle structure-tensor
 * strand tangents in top-down UV coordinates matching UNPACK_FLIP_Y_WEBGL=false.
 */
export function deriveDirectionMap(img) {
  const key = img.currentSrc || img.src
  if (key && directionMapCache.has(key)) {
    return directionMapCache.get(key)
  }

  const w = MAP_WIDTH
  const h = Math.max(2, Math.round((MAP_WIDTH * img.naturalHeight) / Math.max(1, img.naturalWidth)))
  const cv = document.createElement('canvas')
  cv.width = w
  cv.height = h
  const ctx = cv.getContext('2d')
  ctx.drawImage(img, 0, 0, w, h)
  const px = ctx.getImageData(0, 0, w, h).data

  const L = new Float32Array(w * h)
  for (let i = 0; i < w * h; i++) {
    const o = i * 4
    L[i] = (0.2126 * px[o] + 0.7152 * px[o + 1] + 0.0722 * px[o + 2]) / 255
  }

  const ridge = normalise(blur(L, w, h, 8))
  const clump = normalise(blur(L, w, h, 2.2))
  const fine = blur(L, w, h, 0.8)

  const gxx = new Float32Array(w * h)
  const gyy = new Float32Array(w * h)
  const gxy = new Float32Array(w * h)

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x
      const gx = (fine[i + 1] - fine[i - 1]) * 0.5
      // Negate y derivative so +y points screen-up for stroke angle theta.
      const gy = -(fine[i + w] - fine[i - w]) * 0.5
      gxx[i] = gx * gx
      gyy[i] = gy * gy
      gxy[i] = gx * gy
    }
  }

  const Jxx = blur(gxx, w, h, 2.5)
  const Jyy = blur(gyy, w, h, 2.5)
  const Jxy = blur(gxy, w, h, 2.5)

  const data = new Uint8Array(w * h * 4)
  let sx = 0
  let sy = 0
  for (let i = 0; i < w * h; i++) {
    const tr = Jxx[i] + Jyy[i] + 1e-9
    const vx = -(Jxx[i] - Jyy[i]) / tr
    const vy = -(2 * Jxy[i]) / tr
    sx += vx
    sy += vy
    data[i * 4] = Math.round(ridge[i] * 255)
    data[i * 4 + 1] = Math.round(clump[i] * 255)
    data[i * 4 + 2] = Math.round((0.5 + 0.5 * vx) * 255)
    data[i * 4 + 3] = Math.round((0.5 + 0.5 * vy) * 255)
  }

  let dominant = 0.5 * Math.atan2(sy, sx)
  if (Math.abs(Math.cos(dominant)) < 0.2) dominant = Math.PI / 2

  const result = { data, width: w, height: h, dominant }
  if (key) directionMapCache.set(key, result)
  return result
}

/**
 * Canvas uv -> image uv transform matching `img-auto-parallax/src/fit.ts` for
 * `object-fit: cover; object-position: center`.
 */
export function computeCoverFit(boxW, boxH, imgW, imgH) {
  if (!(boxW > 0 && boxH > 0 && imgW > 0 && imgH > 0)) {
    return { scale: [1, 1], offset: [0, 0] }
  }
  const factor = Math.max(boxW / imgW, boxH / imgH)
  const rw = imgW * factor
  const rh = imgH * factor
  return {
    scale: [boxW / rw, boxH / rh],
    offset: [(0.5 * (rw - boxW)) / rw, (0.5 * (rh - boxH)) / rh],
  }
}

/**
 * Edge-safe zoom matching `img-auto-parallax/src/utils.ts` for `zoom="auto"`.
 */
export function computeParallaxZoom(px, py, strength, focus, aspect) {
  const pull = Math.max(Math.abs(px), Math.abs(py))
  const reach = strength * Math.max(focus, 1 - focus) * pull
  return 1 - 2 * Math.max(reach / Math.max(aspect, 1e-4), reach)
}
