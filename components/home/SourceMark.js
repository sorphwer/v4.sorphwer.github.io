import Image from '../Image'
import NotionIcon from '../social-icons/notion.svg'

/** Notion / MDX logo plus label, marking where a post's body comes from. */
export default function SourceMark({ source, className = '' }) {
  return (
    <span className={`inline-flex items-center gap-1.5 align-middle ${className}`}>
      {source === 'notion' ? (
        <NotionIcon className="notion-logo h-3 w-3 shrink-0" aria-hidden="true" />
      ) : (
        <span className="inline-flex rounded-sm bg-white px-0.5">
          <Image src="/static/images/mdx.webp" width={22} height={9} alt="" />
        </span>
      )}
      {source === 'notion' ? 'Notion' : 'MDX'}
    </span>
  )
}
