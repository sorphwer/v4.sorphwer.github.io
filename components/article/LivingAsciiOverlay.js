import { useEffect, useRef } from 'react'
import {
  applyHoverSweepPointer,
  bindClampTexture,
  buildAsciiAtlas,
  computeCoverFit,
  computeParallaxZoom,
  createAsciiProgram,
  createHoverSweepState,
  deriveDirectionMap,
  loadTextureImage,
  stepHoverSweep,
} from '@/lib/livingAscii'
import { subscribeAsciiCanvas } from '@/lib/livingAsciiPool'

/**
 * Pure WebGL 1 directional ASCII stroke layer.
 * - When `parallaxRef` or `depthSrc` is given, renders in 3D mode locked to
 *   `<img-auto-parallax>`'s depth map and live `--img-auto-parallax-x/y` motion.
 * - Otherwise, renders in 2D mode via the shared offscreen WebGL pool.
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
  const poolHandleRef = useRef(null)

  const use3d = Boolean(parallaxRef || depthSrc)
  intensityRef.current = intensity

  useEffect(() => {
    if (poolHandleRef.current) {
      poolHandleRef.current.update({ intensity })
    } else if (drawOnceRef.current) {
      drawOnceRef.current()
    }
  }, [intensity])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return undefined

    if (!use3d) {
      const handle = subscribeAsciiCanvas(canvas, {
        src,
        intensity: intensityRef.current,
      })
      poolHandleRef.current = handle
      return () => {
        poolHandleRef.current = null
        handle?.unsubscribe()
      }
    }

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
    const hoverState = createHoverSweepState()
    let lastClientX = null
    let lastClientY = null
    let lastPointerTime = 0

    const prog = createAsciiProgram(gl)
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
        if (prog?.program) gl.deleteProgram(prog.program)
        if (prog?.vertexBuffer) gl.deleteBuffer(prog.vertexBuffer)
        if (texColor) gl.deleteTexture(texColor)
        if (texDepth) gl.deleteTexture(texDepth)
        if (texMap) gl.deleteTexture(texMap)
        if (texAtlas) gl.deleteTexture(texAtlas)
      }
    }

    if (!prog || !texColor || !texDepth || !texMap || !texAtlas) {
      cleanupGl()
      return undefined
    }

    bindClampTexture(gl, 0, texColor, gl.LINEAR)
    bindClampTexture(gl, 1, texDepth, gl.LINEAR)
    bindClampTexture(gl, 2, texMap, gl.LINEAR)
    bindClampTexture(gl, 3, texAtlas, gl.NEAREST)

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

    const {
      uRes,
      uFitScale,
      uFitOffset,
      uShift,
      uVel,
      uWind,
      uPointer,
      uTrail,
      uSweepVel,
      uZoom,
      uFocus,
      uTime,
      uIntensity,
      uHover,
    } = prog.uniforms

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
      stepHoverSweep(hoverState, dt, reducedMotion)

      gl.useProgram(prog.program)
      gl.uniform2f(uRes, boxW, boxH)
      gl.uniform2f(uFitScale, fit.scale[0], fit.scale[1])
      gl.uniform2f(uFitOffset, fit.offset[0], fit.offset[1])
      gl.uniform2f(uShift, (-px * strength) / aspect, -py * strength)
      gl.uniform2f(uVel, reducedMotion ? 0 : velX, reducedMotion ? 0 : velY)
      gl.uniform2f(uWind, windX, windY)
      gl.uniform2f(uPointer, hoverState.pointerX, hoverState.pointerY)
      gl.uniform2f(uTrail, hoverState.trailX, hoverState.trailY)
      gl.uniform2f(uSweepVel, hoverState.velX, hoverState.velY)
      gl.uniform1f(uZoom, zoom)
      gl.uniform1f(uFocus, focus)
      gl.uniform1f(uTime, phase)
      gl.uniform1f(uIntensity, Math.max(0, Math.min(1, intensityRef.current)))
      gl.uniform1f(uHover, hoverState.hover)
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
            } else {
              hoverState.isInside = false
              hoverState.targetHover = 0
              if (rafId) {
                cancelAnimationFrame(rafId)
                rafId = 0
              }
            }
          })
        : null
    intersectionObserver?.observe(canvas)

    const onPointerMove = (e) => {
      const now = performance.now()
      const dxClient = lastClientX !== null ? e.clientX - lastClientX : 0
      const dyClient = lastClientY !== null ? e.clientY - lastClientY : 0
      const moveDt =
        lastPointerTime > 0 ? Math.max(0.004, Math.min(0.1, (now - lastPointerTime) / 1000)) : 0.016
      lastClientX = e.clientX
      lastClientY = e.clientY
      lastPointerTime = now

      if (reducedMotion || !visible) return

      const rect = canvas.getBoundingClientRect()
      const inside =
        rect.width > 0 &&
        rect.height > 0 &&
        Boolean(canvas.parentElement?.contains(e.target)) &&
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom

      applyHoverSweepPointer(
        hoverState,
        rect,
        e.clientX,
        e.clientY,
        dxClient,
        dyClient,
        moveDt,
        inside
      )
    }

    const clearHover = () => {
      lastClientX = null
      lastClientY = null
      lastPointerTime = 0
      hoverState.isInside = false
      hoverState.targetHover = 0
    }

    const onPointerUp = (e) => {
      if (e.pointerType === 'touch') clearHover()
    }

    const onScroll = () => {
      hoverState.isInside = false
      hoverState.targetHover = 0
    }

    window.addEventListener('pointermove', onPointerMove, { passive: true })
    document.documentElement.addEventListener('pointerleave', clearHover, { passive: true })
    window.addEventListener('blur', clearHover)
    window.addEventListener('pointercancel', clearHover, { passive: true })
    window.addEventListener('pointerup', onPointerUp, { passive: true })
    window.addEventListener('scroll', onScroll, { passive: true })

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
      window.removeEventListener('pointermove', onPointerMove)
      document.documentElement.removeEventListener('pointerleave', clearHover)
      window.removeEventListener('blur', clearHover)
      window.removeEventListener('pointercancel', clearHover)
      window.removeEventListener('pointerup', onPointerUp)
      window.removeEventListener('scroll', onScroll)
      resizeObserver?.disconnect()
      intersectionObserver?.disconnect()
      cleanupGl()
    }
  }, [src, depthSrc, parallaxRef, strength, focus, use3d])

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 block h-full w-full"
      style={{ imageRendering: 'pixelated' }}
    />
  )
}
