/**
 * Manifest of blog post banner photos and precompiled depth maps
 * under public/static/images/banners/.
 */
const BANNER_IDS = [
  'spring-day',
  'spring-light',
  'bali',
  'light-clouds',
  'before-dawn',
  'mountains-and-sea',
  'spring-blossom',
  'beginning-of-summer',
  'jacaranda',
  'digital-rain',
  'autumn-silhouette',
  'chasing-sunset',
  'sunset-harbor',
  'cloud-moon-bird',
]

export const BANNERS = BANNER_IDS.map((id) => ({
  id,
  src: `/static/images/banners/${id}.webp`,
  depthSrc: `/static/images/banners/${id}.depth.png`,
}))

/** FNV-1a: stable 32-bit seed from a slug (matches components/article/art.js). */
function hashSeed(text) {
  let h = 0x811c9dc5
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

/**
 * Resolve the banner asset for a post slug or optional frontmatter override.
 * Overrides may match a manifest `id` or provide a direct `/` or `http` URL.
 */
export function getPostBanner(slug, override) {
  if (override) {
    const matched = BANNERS.find((item) => item.id === override)
    if (matched) return matched
    if (override.startsWith('/') || override.startsWith('http')) {
      return { id: 'custom', src: override, depthSrc: null }
    }
  }
  return BANNERS[hashSeed(String(slug || '')) % BANNERS.length]
}
