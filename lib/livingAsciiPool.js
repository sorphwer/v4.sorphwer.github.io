import {
  applyHoverSweepPointer,
  bindClampTexture,
  buildAsciiAtlas,
  computeCoverFit,
  createAsciiProgram,
  createHoverSweepState,
  deriveDirectionMap,
  loadTextureImage,
  stepHoverSweep,
} from './livingAscii'

const FRAME_INTERVAL_MS = 1000 / 30

let pool = null

function createPool() {
  if (typeof window === 'undefined' || typeof document === 'undefined') return null

  const glCanvas = document.createElement('canvas')
  glCanvas.width = 1
  glCanvas.height = 1

  const gl = glCanvas.getContext('webgl', {
    alpha: true,
    antialias: false,
    depth: false,
    // Keep premultiplied alpha consistent with LivingAsciiOverlay so blitting
    // into 2D canvases preserves translucent glyph contrast without wash-out.
    premultipliedAlpha: true,
  })
  if (!gl) return null

  const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
  const subscribers = new Set()
  const assets = new Map()
  const pendingDeriveQueue = []

  let prog = null
  let texAtlas = null
  let texFlatDepth = null
  let lost = false
  let gen = 0
  let rafId = 0
  let lastAnimDraw = 0
  let lastTickNow = performance.now()
  const startNow = lastTickNow
  let lastClientX = null
  let lastClientY = null
  let lastPointerTime = 0

  const initGlResources = () => {
    if (gl.isContextLost()) return false
    prog = createAsciiProgram(gl)
    if (!prog) return false

    texAtlas = gl.createTexture()
    texFlatDepth = gl.createTexture()
    if (!texAtlas || !texFlatDepth) return false

    const atlas = buildAsciiAtlas()
    bindClampTexture(gl, 3, texAtlas, gl.NEAREST)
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

    bindClampTexture(gl, 1, texFlatDepth, gl.LINEAR)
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

    return true
  }

  if (!initGlResources()) {
    return null
  }

  const ensureAsset = (src) => {
    if (!src || lost || assets.has(src)) return
    const loadGen = gen
    assets.set(src, { status: 'loading' })
    loadTextureImage(src)
      .then((photo) => {
        if (loadGen !== gen || lost) return
        pendingDeriveQueue.push({ src, photo, gen: loadGen })
        scheduleLoop()
      })
      .catch(() => {
        if (loadGen !== gen) return
        assets.set(src, { status: 'error' })
      })
  }

  const processNextDerive = () => {
    while (pendingDeriveQueue.length > 0) {
      const item = pendingDeriveQueue.shift()
      if (item.gen !== gen || lost || gl.isContextLost()) continue

      const { src, photo } = item
      const texColor = gl.createTexture()
      const texMap = gl.createTexture()
      if (!texColor || !texMap) {
        if (!gl.isContextLost()) {
          if (texColor) gl.deleteTexture(texColor)
          if (texMap) gl.deleteTexture(texMap)
        }
        assets.set(src, { status: 'error' })
        return
      }

      bindClampTexture(gl, 0, texColor, gl.LINEAR)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, photo)

      const dir = deriveDirectionMap(photo)
      bindClampTexture(gl, 2, texMap, gl.LINEAR)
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

      assets.set(src, {
        status: 'ready',
        imgW: Math.max(1, photo.naturalWidth),
        imgH: Math.max(1, photo.naturalHeight),
        windX: Math.cos(dir.dominant),
        windY: Math.sin(dir.dominant),
        texColor,
        texMap,
      })

      subscribers.forEach((sub) => {
        if (sub.src === src) sub.needsDraw = true
      })
      return
    }
  }

  const drawSubscriber = (sub, asset, phase) => {
    const { width, height } = sub
    if (glCanvas.width < width) glCanvas.width = width
    if (glCanvas.height < height) glCanvas.height = height

    gl.viewport(0, 0, width, height)
    gl.enable(gl.SCISSOR_TEST)
    gl.scissor(0, 0, width, height)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)

    gl.useProgram(prog.program)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, asset.texColor)
    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, texFlatDepth)
    gl.activeTexture(gl.TEXTURE2)
    gl.bindTexture(gl.TEXTURE_2D, asset.texMap)
    gl.activeTexture(gl.TEXTURE3)
    gl.bindTexture(gl.TEXTURE_2D, texAtlas)

    const fit = computeCoverFit(width, height, asset.imgW, asset.imgH)
    const u = prog.uniforms
    gl.uniform2f(u.uRes, width, height)
    gl.uniform2f(u.uFitScale, fit.scale[0], fit.scale[1])
    gl.uniform2f(u.uFitOffset, fit.offset[0], fit.offset[1])
    gl.uniform2f(u.uShift, 0, 0)
    gl.uniform2f(u.uVel, 0, 0)
    gl.uniform2f(u.uWind, asset.windX, asset.windY)
    gl.uniform2f(u.uPointer, sub.pointerX, sub.pointerY)
    gl.uniform2f(u.uTrail, sub.trailX, sub.trailY)
    gl.uniform2f(u.uSweepVel, sub.velX, sub.velY)
    gl.uniform1f(u.uZoom, 1)
    gl.uniform1f(u.uFocus, 0.5)
    gl.uniform1f(u.uTime, phase)
    gl.uniform1f(u.uIntensity, Math.max(0, Math.min(1, sub.intensity)))
    gl.uniform1f(u.uHover, sub.hover)
    gl.drawArrays(gl.TRIANGLES, 0, 3)

    if (sub.canvas.width !== width) sub.canvas.width = width
    if (sub.canvas.height !== height) sub.canvas.height = height
    sub.ctx2d.imageSmoothingEnabled = false
    sub.ctx2d.clearRect(0, 0, width, height)
    sub.ctx2d.drawImage(glCanvas, 0, glCanvas.height - height, width, height, 0, 0, width, height)
  }

  const shouldKeepRunning = (reducedMotion) => {
    if (lost || subscribers.size === 0) return false
    if (pendingDeriveQueue.length > 0) return true

    let keep = false
    subscribers.forEach((sub) => {
      if (!sub.visible || sub.width <= 0 || sub.height <= 0) return
      const asset = assets.get(sub.src)
      if (!asset || asset.status !== 'ready') return
      if (!reducedMotion || sub.needsDraw) keep = true
    })
    return keep
  }

  const tick = (now) => {
    rafId = 0
    if (lost || subscribers.size === 0 || gl.isContextLost()) return

    const dt = Math.max(0.001, Math.min(0.1, (now - lastTickNow) / 1000))
    lastTickNow = now

    processNextDerive()

    const reducedMotion = reducedMotionQuery.matches
    const animDue = !reducedMotion && now - lastAnimDraw >= FRAME_INTERVAL_MS
    if (animDue) lastAnimDraw = now

    const phase = reducedMotion ? 0 : (((now - startNow) / 1000) % 12) / 12

    subscribers.forEach((sub) => {
      if (!sub.visible || sub.width <= 0 || sub.height <= 0) return
      const asset = assets.get(sub.src)
      if (!asset || asset.status !== 'ready') return

      const interacting = stepHoverSweep(sub, dt, reducedMotion)
      if (!sub.needsDraw && !animDue && !interacting) return
      drawSubscriber(sub, asset, phase)
      sub.needsDraw = false
    })

    if (shouldKeepRunning(reducedMotion)) {
      rafId = requestAnimationFrame(tick)
    }
  }

  const scheduleLoop = () => {
    if (lost || rafId || subscribers.size === 0) return
    lastTickNow = performance.now()
    rafId = requestAnimationFrame(tick)
  }

  const onPointerMove = (e) => {
    const now = performance.now()
    const dxClient = lastClientX !== null ? e.clientX - lastClientX : 0
    const dyClient = lastClientY !== null ? e.clientY - lastClientY : 0
    const moveDt =
      lastPointerTime > 0 ? Math.max(0.004, Math.min(0.1, (now - lastPointerTime) / 1000)) : 0.016
    lastClientX = e.clientX
    lastClientY = e.clientY
    lastPointerTime = now

    if (reducedMotionQuery.matches || subscribers.size === 0) return

    let shouldSchedule = false
    subscribers.forEach((sub) => {
      if (!sub.visible || sub.width <= 0 || sub.height <= 0) {
        if (sub.isInside) {
          sub.isInside = false
          sub.targetHover = 0
          shouldSchedule = true
        }
        return
      }
      const rect = sub.canvas.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return

      const inside =
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom

      if (
        applyHoverSweepPointer(sub, rect, e.clientX, e.clientY, dxClient, dyClient, moveDt, inside)
      ) {
        shouldSchedule = true
      }
    })

    if (shouldSchedule) scheduleLoop()
  }

  const resetAllHovers = (clearLastPos) => {
    if (clearLastPos) {
      lastClientX = null
      lastClientY = null
      lastPointerTime = 0
    }
    let changed = false
    subscribers.forEach((sub) => {
      if (sub.isInside || sub.targetHover > 0) {
        sub.isInside = false
        sub.targetHover = 0
        changed = true
      }
    })
    if (changed) scheduleLoop()
  }

  const clearHover = () => resetAllHovers(true)
  const onPointerUp = (e) => {
    if (e.pointerType === 'touch') clearHover()
  }
  const onScroll = () => resetAllHovers(false)

  window.addEventListener('pointermove', onPointerMove, { passive: true })
  document.documentElement.addEventListener('pointerleave', clearHover, { passive: true })
  window.addEventListener('blur', clearHover)
  window.addEventListener('pointercancel', clearHover, { passive: true })
  window.addEventListener('pointerup', onPointerUp, { passive: true })
  window.addEventListener('scroll', onScroll, { passive: true })

  glCanvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault()
    lost = true
    if (rafId) {
      cancelAnimationFrame(rafId)
      rafId = 0
    }
    gen += 1
    assets.clear()
    pendingDeriveQueue.length = 0
    prog = null
    texAtlas = null
    texFlatDepth = null
  })

  glCanvas.addEventListener('webglcontextrestored', () => {
    lost = false
    if (!initGlResources()) {
      lost = true
      return
    }
    subscribers.forEach((sub) => {
      if (sub.visible) {
        sub.needsDraw = true
        ensureAsset(sub.src)
      }
    })
    scheduleLoop()
  })

  return {
    subscribe(canvas, { src, intensity = 1 }) {
      const ctx2d = canvas.getContext('2d')
      if (!ctx2d) return null

      const width = Math.max(0, Math.round(canvas.clientWidth))
      const height = Math.max(0, Math.round(canvas.clientHeight))
      if (width > 0 && canvas.width !== width) canvas.width = width
      if (height > 0 && canvas.height !== height) canvas.height = height

      const hasIO = typeof IntersectionObserver !== 'undefined'
      const sub = {
        canvas,
        ctx2d,
        src,
        intensity,
        width,
        height,
        visible: !hasIO,
        needsDraw: true,
        ...createHoverSweepState(),
      }
      subscribers.add(sub)

      const resizeObserver =
        typeof ResizeObserver !== 'undefined'
          ? new ResizeObserver(() => {
              const nextW = Math.max(0, Math.round(canvas.clientWidth))
              const nextH = Math.max(0, Math.round(canvas.clientHeight))
              sub.width = nextW
              sub.height = nextH
              if (nextW > 0 && canvas.width !== nextW) canvas.width = nextW
              if (nextH > 0 && canvas.height !== nextH) canvas.height = nextH
              sub.needsDraw = true
              scheduleLoop()
            })
          : null
      resizeObserver?.observe(canvas)

      const intersectionObserver = hasIO
        ? new IntersectionObserver(
            (entries) => {
              const isIntersecting = entries[0]?.isIntersecting ?? true
              sub.visible = isIntersecting
              if (isIntersecting) {
                ensureAsset(sub.src)
                sub.needsDraw = true
                scheduleLoop()
              }
            },
            { rootMargin: '150px 0px' }
          )
        : null
      if (intersectionObserver) {
        intersectionObserver.observe(canvas)
      } else {
        ensureAsset(sub.src)
        scheduleLoop()
      }

      return {
        update({ src: nextSrc, intensity: nextIntensity }) {
          if (nextIntensity !== undefined && nextIntensity !== sub.intensity) {
            sub.intensity = nextIntensity
            sub.needsDraw = true
          }
          if (nextSrc !== undefined && nextSrc !== sub.src) {
            sub.src = nextSrc
            if (sub.width > 0 && sub.height > 0) {
              sub.ctx2d.clearRect(0, 0, sub.width, sub.height)
            }
            sub.needsDraw = true
            if (sub.visible) ensureAsset(sub.src)
          }
          scheduleLoop()
        },
        unsubscribe() {
          resizeObserver?.disconnect()
          intersectionObserver?.disconnect()
          subscribers.delete(sub)
          if (subscribers.size === 0 && rafId) {
            cancelAnimationFrame(rafId)
            rafId = 0
          }
        },
      }
    },
  }
}

function getPool() {
  if (!pool) pool = createPool()
  return pool
}

/**
 * Subscribe a 2D `<canvas>` to the shared offscreen WebGL 1 directional ASCII
 * renderer (no 3D depth parallax). Returns `{ update, unsubscribe }` or `null`.
 */
export function subscribeAsciiCanvas(canvas, options) {
  if (!canvas) return null
  const instance = getPool()
  if (!instance) return null
  return instance.subscribe(canvas, options)
}
