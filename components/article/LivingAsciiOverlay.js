import { useEffect, useRef } from 'react'
import {
  buildAsciiAtlas,
  computeCoverFit,
  computeParallaxZoom,
  deriveDirectionMap,
} from '@/lib/livingAscii'

const VERTEX_SOURCE = `
attribute vec2 position;
void main() {
  gl_Position = vec4(position, 0.0, 1.0);
}
`

const FRAGMENT_SOURCE = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

uniform sampler2D tColor, tDepth, tMap, tAtlas;
uniform vec2 uRes, uFitScale, uFitOffset, uShift, uVel, uWind;
uniform float uZoom, uFocus, uTime, uIntensity;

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
  float ang = theta + (wave + pointerTurn) * (0.45 + 0.55 * mapSample.g);

  float pool = 0.94 + 0.12 * sin(TAU * (dot(source, uWind) * 1.4 - uTime));
  c = clamp(c * mix(1.0, pool, 0.35 + 0.65 * nearness), 0.0, 1.0);
  c = clamp(mix(vec3(luma(c)), c, 1.15) * 1.04, 0.0, 1.0);

  float l = luma(c);
  float v = smoothstep(0.0, 0.8, l);
  float wrappedAng = mod(mod(ang, PI) + PI, PI);
  float bin = mod(floor((wrappedAng / PI) * 8.0 + 0.5), 8.0);

  float idx;
  if (conf > 0.22 && v > 0.04) {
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

function loadTextureImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.decoding = 'async'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error(`Failed to load ${url}`))
    img.src = url
  })
}

/**
 * Pure WebGL 1 directional ASCII stroke layer locked to `<img-auto-parallax>`'s
 * 3D depth map and live `--img-auto-parallax-x` / `--img-auto-parallax-y` motion.
 */
export default function LivingAsciiOverlay({
  src,
  depthSrc,
  parallaxRef,
  intensity = 1,
  strength = 0.035,
  focus = 0.5,
}) {
  const canvasRef = useRef(null)
  const intensityRef = useRef(intensity)
  const drawOnceRef = useRef(null)

  intensityRef.current = intensity

  useEffect(() => {
    if (drawOnceRef.current) drawOnceRef.current()
  }, [intensity])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return undefined

    const gl = canvas.getContext('webgl', {
      alpha: true,
      antialias: false,
      depth: false,
      // The shader writes premultiplied colour; asking for the default
      // (premultiplied) surface keeps Safari and Windows Chrome compositing
      // the translucent ASCII layer the same way as macOS Chrome.
      premultipliedAlpha: true,
    })
    if (!gl) return undefined

    let cancelled = false
    let disposed = false
    let rafId = 0
    let visible = true
    let ready = false
    let imgW = 1
    let imgH = 1
    let windX = 1
    let windY = 0
    let boxW = Math.max(1, Math.round(canvas.clientWidth))
    let boxH = Math.max(1, Math.round(canvas.clientHeight))
    let prevX = 0
    let prevY = 0
    let velX = 0
    let velY = 0
    let lastNow = performance.now()
    const startNow = lastNow

    const program = gl.createProgram()
    const vertexBuffer = gl.createBuffer()
    const texColor = gl.createTexture()
    const texDepth = gl.createTexture()
    const texMap = gl.createTexture()
    const texAtlas = gl.createTexture()

    const cleanupGl = () => {
      if (disposed) return
      disposed = true
      drawOnceRef.current = null
      if (rafId) cancelAnimationFrame(rafId)
      if (!gl.isContextLost()) {
        gl.useProgram(null)
        if (program) gl.deleteProgram(program)
        if (vertexBuffer) gl.deleteBuffer(vertexBuffer)
        if (texColor) gl.deleteTexture(texColor)
        if (texDepth) gl.deleteTexture(texDepth)
        if (texMap) gl.deleteTexture(texMap)
        if (texAtlas) gl.deleteTexture(texAtlas)
      }
    }

    if (!program || !vertexBuffer || !texColor || !texDepth || !texMap || !texAtlas) {
      cleanupGl()
      return undefined
    }

    const compileShader = (type, source) => {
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

    const vs = compileShader(gl.VERTEX_SHADER, VERTEX_SOURCE)
    const fs = compileShader(gl.FRAGMENT_SHADER, FRAGMENT_SOURCE)
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs)
      if (fs) gl.deleteShader(fs)
      cleanupGl()
      return undefined
    }

    gl.attachShader(program, vs)
    gl.attachShader(program, fs)
    gl.linkProgram(program)
    gl.deleteShader(vs)
    gl.deleteShader(fs)

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      cleanupGl()
      return undefined
    }

    gl.useProgram(program)
    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
    const posLoc = gl.getAttribLocation(program, 'position')
    gl.enableVertexAttribArray(posLoc)
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0)
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)

    const bindTex = (unit, name, tex, filter) => {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_2D, tex)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      gl.uniform1i(gl.getUniformLocation(program, name), unit)
    }

    bindTex(0, 'tColor', texColor, gl.LINEAR)
    bindTex(1, 'tDepth', texDepth, gl.LINEAR)
    bindTex(2, 'tMap', texMap, gl.LINEAR)
    bindTex(3, 'tAtlas', texAtlas, gl.NEAREST)

    const atlas = buildAsciiAtlas()
    gl.activeTexture(gl.TEXTURE3)
    gl.bindTexture(gl.TEXTURE_2D, texAtlas)
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      atlas.width,
      atlas.height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      atlas.data
    )

    const uRes = gl.getUniformLocation(program, 'uRes')
    const uFitScale = gl.getUniformLocation(program, 'uFitScale')
    const uFitOffset = gl.getUniformLocation(program, 'uFitOffset')
    const uShift = gl.getUniformLocation(program, 'uShift')
    const uVel = gl.getUniformLocation(program, 'uVel')
    const uWind = gl.getUniformLocation(program, 'uWind')
    const uZoom = gl.getUniformLocation(program, 'uZoom')
    const uFocus = gl.getUniformLocation(program, 'uFocus')
    const uTime = gl.getUniformLocation(program, 'uTime')
    const uIntensity = gl.getUniformLocation(program, 'uIntensity')

    const syncCanvasSize = () => {
      const w = Math.max(1, Math.round(canvas.clientWidth))
      const h = Math.max(1, Math.round(canvas.clientHeight))
      boxW = w
      boxH = h
      if (canvas.width !== w) canvas.width = w
      if (canvas.height !== h) canvas.height = h
      gl.viewport(0, 0, w, h)
    }

    syncCanvasSize()

    const reducedMotion =
      typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

    const renderFrame = (now) => {
      if (cancelled || disposed || !ready || gl.isContextLost()) return

      const dt = Math.max(0.001, Math.min(0.1, (now - lastNow) / 1000))
      lastNow = now

      let px = 0
      let py = 0
      if (!reducedMotion && parallaxRef?.current) {
        const st = parallaxRef.current.style
        const rawX = parseFloat(st.getPropertyValue('--img-auto-parallax-x'))
        const rawY = parseFloat(st.getPropertyValue('--img-auto-parallax-y'))
        if (Number.isFinite(rawX)) px = rawX
        if (Number.isFinite(rawY)) py = rawY
      }

      const instVx = (px - prevX) / dt
      const instVy = (py - prevY) / dt
      prevX = px
      prevY = py

      const blend = 1 - Math.exp(-dt / 0.14)
      velX = velX * Math.exp(-dt / 0.25) + (instVx * 0.18 - velX) * blend
      velY = velY * Math.exp(-dt / 0.25) + (instVy * 0.18 - velY) * blend

      const fit = computeCoverFit(boxW, boxH, imgW, imgH)
      const aspect = imgW / Math.max(1, imgH)
      const zoom = computeParallaxZoom(px, py, strength, focus, aspect)
      const phase = reducedMotion ? 0 : (((now - startNow) / 1000) % 12) / 12

      gl.useProgram(program)
      gl.uniform2f(uRes, boxW, boxH)
      gl.uniform2f(uFitScale, fit.scale[0], fit.scale[1])
      gl.uniform2f(uFitOffset, fit.offset[0], fit.offset[1])
      gl.uniform2f(uShift, (-px * strength) / aspect, -py * strength)
      gl.uniform2f(uVel, reducedMotion ? 0 : velX, reducedMotion ? 0 : velY)
      gl.uniform2f(uWind, windX, windY)
      gl.uniform1f(uZoom, zoom)
      gl.uniform1f(uFocus, focus)
      gl.uniform1f(uTime, phase)
      gl.uniform1f(uIntensity, Math.max(0, Math.min(1, intensityRef.current)))
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }

    drawOnceRef.current = () => renderFrame(performance.now())

    const tick = (now) => {
      rafId = 0
      if (cancelled || disposed || !visible || reducedMotion) return
      renderFrame(now)
      rafId = requestAnimationFrame(tick)
    }

    const startLoop = () => {
      if (cancelled || disposed || !ready) return
      if (reducedMotion) {
        renderFrame(performance.now())
        return
      }
      if (!rafId && visible) {
        lastNow = performance.now()
        rafId = requestAnimationFrame(tick)
      }
    }

    const resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => {
            syncCanvasSize()
            if (ready) renderFrame(performance.now())
          })
        : null
    resizeObserver?.observe(canvas)

    const intersectionObserver =
      typeof IntersectionObserver !== 'undefined'
        ? new IntersectionObserver((entries) => {
            visible = entries[0]?.isIntersecting ?? true
            if (visible) {
              startLoop()
            } else if (rafId) {
              cancelAnimationFrame(rafId)
              rafId = 0
            }
          })
        : null
    intersectionObserver?.observe(canvas)

    Promise.all([
      loadTextureImage(src),
      depthSrc ? loadTextureImage(depthSrc).catch(() => null) : Promise.resolve(null),
    ])
      .then(([photo, depthImg]) => {
        if (cancelled || disposed || gl.isContextLost()) return
        imgW = Math.max(1, photo.naturalWidth)
        imgH = Math.max(1, photo.naturalHeight)

        gl.activeTexture(gl.TEXTURE0)
        gl.bindTexture(gl.TEXTURE_2D, texColor)
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo)

        gl.activeTexture(gl.TEXTURE1)
        gl.bindTexture(gl.TEXTURE_2D, texDepth)
        if (depthImg) {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, depthImg)
        } else {
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.LUMINANCE,
            1,
            1,
            0,
            gl.LUMINANCE,
            gl.UNSIGNED_BYTE,
            new Uint8Array([128])
          )
        }

        const dir = deriveDirectionMap(photo)
        windX = Math.cos(dir.dominant)
        windY = Math.sin(dir.dominant)
        gl.activeTexture(gl.TEXTURE2)
        gl.bindTexture(gl.TEXTURE_2D, texMap)
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          dir.width,
          dir.height,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          dir.data
        )

        ready = true
        syncCanvasSize()
        renderFrame(performance.now())
        startLoop()
      })
      .catch(() => {
        // Keep the underlying parallax photo if texture loading fails.
      })

    return () => {
      cancelled = true
      resizeObserver?.disconnect()
      intersectionObserver?.disconnect()
      cleanupGl()
    }
  }, [src, depthSrc, parallaxRef, strength, focus])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 block h-full w-full"
      style={{ imageRendering: 'pixelated' }}
    />
  )
}
