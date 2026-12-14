import { useEffect, useRef, useState } from 'react'
import { getPostBanner } from '@/lib/banners'
import LivingAsciiOverlay from './LivingAsciiOverlay'

const PARALLAX_SCRIPT_SRC = '/static/vendor/img-auto-parallax/define.mjs'
const BANNER_STRENGTH = 0.035

function ensureParallaxDefined() {
  if (typeof window === 'undefined' || !('customElements' in window)) return
  if (window.customElements.get('img-auto-parallax')) return
  if (document.querySelector('script[data-img-auto-parallax]')) return

  const script = document.createElement('script')
  script.type = 'module'
  script.src = PARALLAX_SCRIPT_SRC
  script.dataset.imgAutoParallax = 'true'
  document.head.appendChild(script)
}

/**
 * Post banner & card cover backed by static photography WebP assets and
 * precompiled depth maps via `<img-auto-parallax>` + 3D-synced `LivingAsciiOverlay`
 * when `interactive` is true.
 */
export default function PostBanner({
  seed,
  banner,
  interactive = false,
  priority = false,
  className = '',
}) {
  const asset = getPostBanner(seed, banner)
  const loading = priority ? 'eager' : 'lazy'
  const [asciiStrength, setAsciiStrength] = useState(100)
  const parallaxRef = useRef(null)

  useEffect(() => {
    if (interactive) {
      ensureParallaxDefined()
    }
  }, [interactive])

  if (interactive) {
    return (
      <div className={`relative overflow-hidden bg-gray-100 dark:bg-gray-900 ${className}`}>
        <img
          src={asset.src}
          alt=""
          aria-hidden="true"
          loading={loading}
          decoding="async"
          className="absolute inset-0 block h-full w-full object-cover object-center"
        />
        <img-auto-parallax
          ref={parallaxRef}
          key={asset.src}
          aria-hidden="true"
          src={asset.src}
          src-depth={asset.depthSrc || undefined}
          alt=""
          loading={loading}
          decoding="async"
          strength={String(BANNER_STRENGTH)}
          trigger="hover gyro scroll"
          trigger-hover-target="document"
          zoom="auto"
          style={{
            display: 'block',
            position: 'relative',
            width: '100%',
            height: '100%',
            objectFit: 'cover',
            objectPosition: 'center',
          }}
        />
        {asciiStrength > 0 && (
          <LivingAsciiOverlay
            src={asset.src}
            depthSrc={asset.depthSrc}
            parallaxRef={parallaxRef}
            intensity={asciiStrength / 100}
            strength={BANNER_STRENGTH}
            focus={0.5}
          />
        )}
        <label className="absolute top-3 right-3 z-10 flex items-center gap-2 rounded-full border border-white/15 bg-black/45 px-2.5 py-1 text-[11px] font-medium text-white/90 opacity-80 backdrop-blur-sm transition-opacity hover:opacity-100">
          <span>ASCII</span>
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={asciiStrength}
            onChange={(e) => setAsciiStrength(Number(e.target.value))}
            aria-label="ASCII overlay intensity"
            className="h-1 w-24 cursor-pointer accent-white"
          />
          <span className="w-8 text-right tabular-nums">{asciiStrength}%</span>
        </label>
      </div>
    )
  }

  return (
    <div
      aria-hidden="true"
      className={`relative overflow-hidden bg-gray-100 dark:bg-gray-900 ${className}`}
    >
      <img
        src={asset.src}
        alt=""
        loading={loading}
        decoding="async"
        className="block h-full w-full object-cover object-center transition-transform duration-300 group-hover:scale-[1.03]"
      />
    </div>
  )
}
