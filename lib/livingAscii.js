/**
 * Directional ASCII stroke atlas, structure-tensor analysis, and cover/parallax
 * geometry helpers, ported from yusen-dev/living-ascii (MIT) and
 * antfu/img-auto-parallax (MIT) for zero-dependency WebGL 1 rendering.
 */

export const CELL_W = 5
export const CELL_H = 7
export const RAMP = ' .:-+=o*#@'
export const BINS = 8

export const ASCII_VERTEX_SOURCE = `
attribute vec2 position;
void main() {
  gl_Position = vec4(position, 0.0, 1.0);
}
`

export const ASCII_FRAGMENT_SOURCE = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform sampler2D tColor, tDepth, tMap, tAtlas;
uniform vec2 uRes, uFitScale, uFitOffset, uShift, uVel, uWind;
uniform vec2 uPointer, uTrail, uSweepVel;
uniform float uZoom, uFocus, uTime, uIntensity, uHover;

const float TAU = 6.28318530718;
const float PI = 3.14159265359;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  vec2 cellSize = vec2(5.0, 7.0);
  vec2 cell = floor(gl_FragCoord.xy / cellSize);
  vec2 local = fract(gl_FragCoord.xy / cellSize);
  vec2 cellPx = (cell + 0.5) * cellSize;

  vec2 uv = vec2(cellPx.x / max(uRes.x, 1.0), 1.0 - cellPx.y / max(uRes.y, 1.0));
  vec2 image = uv * uFitScale + uFitOffset;
  if (any(lessThan(image, vec2(0.0))) || any(greaterThan(image, vec2(1.0)))) {
    gl_FragColor = vec4(0.0);
    return;
  }

  vec2 centre = (image - 0.5) * uZoom + 0.5;
  vec2 source = centre;
  float nearness = texture2D(tDepth, centre).r;

  if (abs(uShift.x) + abs(uShift.y) > 0.000001) {
    vec2 previous = centre - uShift * (1.0 - uFocus);
    float previousGap = texture2D(tDepth, previous).r - 1.0;
    for (int i = 1; i <= 12; i++) {
      float layer = 1.0 - float(i) / 12.0;
      vec2 candidate = centre - uShift * (layer - uFocus);
      float gap = texture2D(tDepth, candidate).r - layer;
      if (gap >= 0.0) {
        float fraction = -previousGap / max(gap - previousGap, 0.00001);
        source = mix(previous, candidate, fraction);
        nearness = layer;
        break;
      }
      previous = candidate;
      previousGap = gap;
    }
  }

  source = clamp(source, 0.0, 1.0);
  vec2 tap = (uFitScale / max(uRes, vec2(1.0))) * 1.5;
  vec3 c00 = texture2D(tColor, clamp(source + vec2(-tap.x, -tap.y), 0.0, 1.0)).rgb;
  vec3 c10 = texture2D(tColor, clamp(source + vec2( tap.x, -tap.y), 0.0, 1.0)).rgb;
  vec3 c01 = texture2D(tColor, clamp(source + vec2(-tap.x,  tap.y), 0.0, 1.0)).rgb;
  vec3 c11 = texture2D(tColor, clamp(source + vec2( tap.x,  tap.y), 0.0, 1.0)).rgb;
  vec3 cAvg = 0.25 * (c00 + c10 + c01 + c11);
  vec3 cMax = max(max(c00, c10), max(c01, c11));
  vec3 c = mix(cAvg, cMax, 0.25);

  vec4 mapSample = texture2D(tMap, source);
  vec2 sv = mapSample.ba * 2.0 - 1.0;
  float svLen = length(sv);
  float conf = clamp(svLen * 1.4, 0.0, 1.0);
  float theta = svLen > 0.0001 ? 0.5 * atan(sv.y, sv.x) : 0.0;

  float wave = 0.22 * sin(TAU * (dot(source, uWind) * 2.2 - uTime * 2.0))
             + 0.14 * sin(TAU * (dot(source, vec2(-uWind.y, uWind.x)) * 3.1 + uTime));
  float pointerTurn = clamp((uVel.x * 0.45 - uVel.y * 0.35) * (0.4 + 0.6 * nearness), -0.45, 0.45);

  float brush = 0.0;
  float tipGlow = 0.0;
  float speed = 0.0;
  float sweepTurn = 0.0;
  float sweepConf = 0.0;
  float hoverAmt = clamp(uHover, 0.0, 1.0);
  if (hoverAmt > 0.001) {
    vec2 aspectScale = vec2(uRes.x / max(uRes.y, 1.0), 1.0);
    vec2 p = uv * aspectScale;
    vec2 a = uTrail * aspectScale;
    vec2 b = uPointer * aspectScale;
    vec2 ab = b - a;
    float abLen2 = dot(ab, ab);
    float proj = abLen2 > 0.00001 ? clamp(dot(p - a, ab) / abLen2, 0.0, 1.0) : 1.0;
    float distSeg = length(p - (a + ab * proj));
    float radius = mix(0.16, 0.24, proj);
    brush = exp(-(distSeg * distSeg) / (2.0 * radius * radius)) * mix(0.55, 1.0, proj) * hoverAmt;

    float distTip = length(p - b);
    tipGlow = exp(-(distTip * distTip) / (2.0 * 0.19 * 0.19)) * hoverAmt;

    vec2 velScreen = vec2(uSweepVel.x * aspectScale.x, -uSweepVel.y);
    speed = clamp(length(velScreen) * 0.42, 0.0, 1.0);
    if (speed > 0.01) {
      float sweepAng = atan(velScreen.y, velScreen.x);
      float delta = mod(sweepAng - theta + 0.5 * PI, PI) - 0.5 * PI;
      sweepTurn += delta * brush * speed * 0.92;
      sweepConf += brush * speed * 0.55;
    }

    vec2 toTip = p - b;
    float radialAng = length(toTip) > 0.001 ? atan(-toTip.y, toTip.x) + 0.5 * PI : 0.0;
    float radialDelta = mod(radialAng - theta + 0.5 * PI, PI) - 0.5 * PI;
    float ripple = sin(distTip * 22.0 - TAU * 6.0 * uTime) * 0.26 * tipGlow;
    sweepTurn += radialDelta * 0.34 * tipGlow * (1.0 - 0.65 * speed) + ripple;
    sweepConf += 0.20 * tipGlow;
  }

  float ang = theta + (wave + pointerTurn) * (0.45 + 0.55 * mapSample.g) + sweepTurn;

  float pool = 0.94 + 0.12 * sin(TAU * (dot(source, uWind) * 1.4 - uTime));
  c = clamp(c * mix(1.0, pool, 0.35 + 0.65 * nearness), 0.0, 1.0);
  c = clamp(mix(vec3(luma(c)), c, 1.15 + 0.18 * brush) * 1.04, 0.0, 1.0);
  c = clamp(c * (1.0 + 0.15 * brush + 0.08 * tipGlow) + vec3(0.025) * brush * speed, 0.0, 1.0);

  float l = luma(c);
  float v = smoothstep(0.0, 0.8, l);
  float wrappedAng = mod(mod(ang, PI) + PI, PI);
  float bin = mod(floor((wrappedAng / PI) * 8.0 + 0.5), 8.0);
  float effConf = clamp(conf + sweepConf, 0.0, 1.0);

  float idx;
  if (effConf > 0.22 && v > 0.04) {
    float weight = v < 0.14 ? 0.0 : v < 0.36 ? 1.0 : v < 0.65 ? 2.0 : 3.0;
    idx = 10.0 + weight * 8.0 + bin;
  } else {
    idx = clamp(floor(pow(v, 1.25) * 10.0), 0.0, 9.0);
  }

  vec2 atlasSample = texture2D(tAtlas, vec2((idx + local.x) / 42.0, local.y)).rg;
  float m = atlasSample.r;
  float f = atlasSample.g;

  float target = l * (0.84 + 0.16 * smoothstep(0.15, 0.7, l));
  float mxCh = max(c.r, max(c.g, c.b));
  vec3 hue = c / max(mxCh, 0.0001);
  float boost = mix(2.0, 1.3, smoothstep(0.2, 0.7, l));
  float gv = min(min(1.0, mxCh * boost), target / max(f * max(luma(hue), 0.0001), 0.0001));
  vec3 ink = hue * gv;
  float shoulder = smoothstep(0.75, 1.0, gv);
  ink = mix(ink, vec3(luma(ink)) * vec3(1.04, 1.0, 0.82), 0.35 * shoulder);
  float lg = luma(ink);
  float b = f < 0.999
    ? clamp((target - f * lg) / ((1.0 - f) * max(l, 0.0001)), 0.0, 1.0 / max(mxCh, 0.0001))
    : 0.0;

  vec3 col = m > 0.5 ? ink : c * b;
  vec2 uvOut = gl_FragCoord.xy / max(uRes, vec2(1.0));
  vec2 vg = (uvOut - 0.5) * vec2(1.15, 0.85);
  col *= 1.0 - 0.22 * pow(clamp(dot(vg, vg) * 2.4, 0.0, 1.0), 1.6);

  float alpha = mix(0.24, 0.86, step(0.5, m)) * clamp(uIntensity, 0.0, 1.0);
  // Output premultiplied alpha. Some compositors (Safari/CoreAnimation, and
  // Chrome's hardware overlay path on Windows) ignore premultipliedAlpha=false
  // for the swap chain and composite the canvas as if it were already
  // premultiplied, which turns the translucent fill into a bright wash.
  gl_FragColor = vec4(clamp(col, 0.0, 1.0) * alpha, alpha);
}
`

export function loadTextureImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.decoding = 'async'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error(`Failed to load ${url}`))
    img.src = url
  })
}

function compileAsciiShader(gl, type, source) {
  const shader = gl.createShader(type)
  if (!shader) return null
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader)
    return null
  }
  return shader
}

/**
 * Configure a clamp-to-edge 2D texture on the given unit.
 */
export function bindClampTexture(gl, unit, tex, filter) {
  gl.activeTexture(gl.TEXTURE0 + unit)
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
}

/**
 * Compile and link the WebGL 1 directional ASCII program, upload the full-screen
 * triangle buffer, bind sampler units (0: tColor, 1: tDepth, 2: tMap, 3: tAtlas),
 * and resolve uniform locations. Returns `null` after cleaning up on failure.
 */
export function createAsciiProgram(gl) {
  const program = gl.createProgram()
  const vertexBuffer = gl.createBuffer()
  if (!program || !vertexBuffer) {
    if (!gl.isContextLost()) {
      if (program) gl.deleteProgram(program)
      if (vertexBuffer) gl.deleteBuffer(vertexBuffer)
    }
    return null
  }

  const vs = compileAsciiShader(gl, gl.VERTEX_SHADER, ASCII_VERTEX_SOURCE)
  const fs = compileAsciiShader(gl, gl.FRAGMENT_SHADER, ASCII_FRAGMENT_SOURCE)
  if (!vs || !fs) {
    if (!gl.isContextLost()) {
      if (vs) gl.deleteShader(vs)
      if (fs) gl.deleteShader(fs)
      gl.deleteProgram(program)
      gl.deleteBuffer(vertexBuffer)
    }
    return null
  }

  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)
  gl.deleteShader(vs)
  gl.deleteShader(fs)

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    if (!gl.isContextLost()) {
      gl.deleteProgram(program)
      gl.deleteBuffer(vertexBuffer)
    }
    return null
  }

  gl.useProgram(program)
  gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer)
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
  const posLoc = gl.getAttribLocation(program, 'position')
  gl.enableVertexAttribArray(posLoc)
  gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)

  gl.uniform1i(gl.getUniformLocation(program, 'tColor'), 0)
  gl.uniform1i(gl.getUniformLocation(program, 'tDepth'), 1)
  gl.uniform1i(gl.getUniformLocation(program, 'tMap'), 2)
  gl.uniform1i(gl.getUniformLocation(program, 'tAtlas'), 3)

  return {
    program,
    vertexBuffer,
    uniforms: {
      uRes: gl.getUniformLocation(program, 'uRes'),
      uFitScale: gl.getUniformLocation(program, 'uFitScale'),
      uFitOffset: gl.getUniformLocation(program, 'uFitOffset'),
      uShift: gl.getUniformLocation(program, 'uShift'),
      uVel: gl.getUniformLocation(program, 'uVel'),
      uWind: gl.getUniformLocation(program, 'uWind'),
      uPointer: gl.getUniformLocation(program, 'uPointer'),
      uTrail: gl.getUniformLocation(program, 'uTrail'),
      uSweepVel: gl.getUniformLocation(program, 'uSweepVel'),
      uZoom: gl.getUniformLocation(program, 'uZoom'),
      uFocus: gl.getUniformLocation(program, 'uFocus'),
      uTime: gl.getUniformLocation(program, 'uTime'),
      uIntensity: gl.getUniformLocation(program, 'uIntensity'),
      uHover: gl.getUniformLocation(program, 'uHover'),
    },
  }
}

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

function clamp01(value) {
  return Math.max(0, Math.min(1, value))
}

function clampRange(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

/**
 * Initial pointer hover and cursor-sweep spring state for `LivingAsciiOverlay`
 * and `livingAsciiPool`.
 */
export function createHoverSweepState() {
  return {
    pointerX: 0.5,
    pointerY: 0.5,
    targetPointerX: 0.5,
    targetPointerY: 0.5,
    trailX: 0.5,
    trailY: 0.5,
    hover: 0,
    targetHover: 0,
    velX: 0,
    velY: 0,
    isInside: false,
  }
}

/**
 * Update a hover-sweep state from pointer coordinates and bounding rect.
 * Returns true if the state became active or transitioned out of hover.
 */
export function applyHoverSweepPointer(
  state,
  rect,
  clientX,
  clientY,
  dxClient,
  dyClient,
  moveDt,
  inside
) {
  if (inside && rect.width > 0 && rect.height > 0) {
    const nx = clamp01((clientX - rect.left) / rect.width)
    const ny = clamp01((clientY - rect.top) / rect.height)
    if (!state.isInside) {
      state.pointerX = nx
      state.pointerY = ny
      state.trailX = clamp01(nx - (dxClient / rect.width) * 0.6)
      state.trailY = clamp01(ny - (dyClient / rect.height) * 0.6)
      state.velX = clampRange(dxClient / rect.width / moveDt, -5, 5)
      state.velY = clampRange(dyClient / rect.height / moveDt, -5, 5)
    }
    state.targetPointerX = nx
    state.targetPointerY = ny
    state.targetHover = 1
    state.isInside = true
    return true
  }

  if (state.isInside) {
    state.isInside = false
    state.targetHover = 0
    return true
  }

  return false
}

/**
 * Advance spring-damped hover, cursor trail, and sweep velocity by `dt` seconds.
 * Returns true while interaction or decay is still active.
 */
export function stepHoverSweep(state, dt, reducedMotion) {
  const interacting =
    !reducedMotion &&
    (state.targetHover > 0 ||
      state.hover > 0.002 ||
      Math.abs(state.velX) > 0.01 ||
      Math.abs(state.velY) > 0.01 ||
      Math.hypot(state.pointerX - state.trailX, state.pointerY - state.trailY) > 0.003)

  if (interacting) {
    const hoverTau = state.targetHover > state.hover ? 0.08 : 0.24
    const hoverBlend = 1 - Math.exp(-dt / hoverTau)
    state.hover += (state.targetHover - state.hover) * hoverBlend

    const ptrBlend = 1 - Math.exp(-dt / 0.03)
    const prevX = state.pointerX
    const prevY = state.pointerY
    state.pointerX += (state.targetPointerX - state.pointerX) * ptrBlend
    state.pointerY += (state.targetPointerY - state.pointerY) * ptrBlend

    const instVx = clampRange((state.pointerX - prevX) / dt, -6, 6)
    const instVy = clampRange((state.pointerY - prevY) / dt, -6, 6)
    const velDecay = Math.exp(-dt / 0.18)
    if (state.isInside) {
      const velBlend = 1 - Math.exp(-dt / 0.06)
      state.velX = state.velX * velDecay + (instVx - state.velX * velDecay) * velBlend
      state.velY = state.velY * velDecay + (instVy - state.velY * velDecay) * velBlend
    } else {
      state.velX *= velDecay
      state.velY *= velDecay
    }

    const trailBlend = 1 - Math.exp(-dt / 0.11)
    state.trailX += (state.pointerX - state.trailX) * trailBlend
    state.trailY += (state.pointerY - state.trailY) * trailBlend
  } else {
    state.hover = 0
    state.velX = 0
    state.velY = 0
    state.trailX = state.pointerX
    state.trailY = state.pointerY
  }

  return interacting
}
