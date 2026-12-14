/**
 * Static `<img>` wrapper that bypasses Next.js `/_next/image` optimization
 * (assets are pre-compiled to WebP) while preserving `next/image`-compatible props.
 */
const Image = ({
  alt = '',
  loading,
  decoding = 'async',
  priority,
  unoptimized,
  placeholder,
  blurDataURL,
  layout,
  objectFit,
  objectPosition,
  quality,
  loader,
  ...rest
}) => (
  <img alt={alt} loading={loading ?? (priority ? 'eager' : 'lazy')} decoding={decoding} {...rest} />
)

export default Image
