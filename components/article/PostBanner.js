import { useEffect } from 'react'
import { getPostBanner } from '@/lib/banners'

const PARALLAX_SCRIPT_SRC = '/static/vendor/img-auto-parallax/define.mjs'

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
 * precompiled depth maps via `<img-auto-parallax>` when `interactive` is true.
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

  useEffect(() => {
    if (interactive) {
      ensureParallaxDefined()
    }
  }, [interactive])

  if (interactive) {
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
          className="absolute inset-0 block h-full w-full object-cover object-center"
        />
        <img-auto-parallax
          key={asset.src}
          src={asset.src}
          src-depth={asset.depthSrc || undefined}
          alt=""
          loading={loading}
          decoding="async"
          strength="0.035"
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
