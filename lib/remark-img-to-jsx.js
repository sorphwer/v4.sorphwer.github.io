import { visit } from 'unist-util-visit'
import sizeOf from 'image-size'
import fs from 'fs'
import path from 'path'

const PUBLIC_DIR = path.join(process.cwd(), 'public')

function resolveLocalImage(rawUrl) {
  if (!rawUrl || /^(?:https?:)?\/\/|^data:/i.test(rawUrl)) return null
  const cleanUrl = rawUrl.split(/[?#]/)[0]
  if (!cleanUrl.startsWith('/')) return null

  let decoded
  try {
    decoded = decodeURIComponent(cleanUrl)
  } catch {
    return null
  }

  if (/\.(?:svg|gif)$/i.test(decoded)) return null

  const filePath = path.resolve(PUBLIC_DIR, `.${decoded}`)
  if (!filePath.startsWith(PUBLIC_DIR + path.sep) || !fs.existsSync(filePath)) return null

  try {
    const dimensions = sizeOf(filePath)
    if (!dimensions?.width || !dimensions?.height) return null
    return { width: dimensions.width, height: dimensions.height }
  } catch {
    return null
  }
}

function toImageJsx(imageNode, dimensions, type) {
  imageNode.type = type
  imageNode.name = 'Image'
  imageNode.attributes = [
    { type: 'mdxJsxAttribute', name: 'alt', value: imageNode.alt || '' },
    { type: 'mdxJsxAttribute', name: 'src', value: imageNode.url },
    { type: 'mdxJsxAttribute', name: 'width', value: dimensions.width },
    { type: 'mdxJsxAttribute', name: 'height', value: dimensions.height },
  ]
}

export default function remarkImgToJsx() {
  return (tree) => {
    visit(
      tree,
      // Visit paragraph nodes that contain at least one markdown image
      (node) => node.type === 'paragraph' && node.children.some((n) => n.type === 'image'),
      (node) => {
        const meaningful = node.children.filter((n) => !(n.type === 'text' && !n.value.trim()))

        // Standalone single-image paragraph: unwrap <p> into <div> to avoid invalid nesting
        if (meaningful.length === 1 && meaningful[0].type === 'image') {
          const imageNode = meaningful[0]
          const dimensions = resolveLocalImage(imageNode.url)
          if (dimensions) {
            toImageJsx(imageNode, dimensions, 'mdxJsxFlowElement')
            node.type = 'div'
            node.children = [imageNode]
          }
          return
        }

        // Inline text + image or multi-image paragraph: convert matching images in place
        for (const child of node.children) {
          if (child.type !== 'image') continue
          const dimensions = resolveLocalImage(child.url)
          if (dimensions) {
            toImageJsx(child, dimensions, 'mdxJsxTextElement')
          }
        }
      }
    )
  }
}
