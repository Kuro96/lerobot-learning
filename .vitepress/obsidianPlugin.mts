import path from 'node:path'
import type { Plugin } from 'vite'

const LEROBOT_COMMIT = '7b8becc3678ce997f3ed942d2f46db538642b266'
const LEROBOT_GITHUB = 'https://github.com/huggingface/lerobot'

const CALLOUT_MAP: Record<string, { type: string; defaultTitle: string }> = {
  NOTE: { type: 'info', defaultTitle: '说明' },
  TIP: { type: 'tip', defaultTitle: '提示' },
  IMPORTANT: { type: 'info', defaultTitle: '要点' },
  WARNING: { type: 'warning', defaultTitle: '注意' },
  CAUTION: { type: 'danger', defaultTitle: '警告' },
}

const rControl = /[\u0000-\u001f]/g
const rSpecial = /[\s~`!@#$%^&*()\-_+=[\]{}|\\;:"'“”‘’<>,.?/]+/g
const rCombining = /[\u0300-\u036F]/g

function slugifyHeading(str: string): string {
  return str
    .normalize('NFKD')
    .replace(rCombining, '')
    .replace(rControl, '')
    .replace(rSpecial, '-')
    .replace(/-{2,}/g, '-')
    .replace(/^-+|-+$/g, '')
    .replace(/^(\d)/, '_$1')
    .toLowerCase()
}

function resolveWikiTarget(rawTarget: string, fileDirRel: string): string {
  const clean = rawTarget.replace(/\\+$/, '').trim()
  const hashIdx = clean.indexOf('#')
  const pagePart = hashIdx >= 0 ? clean.slice(0, hashIdx).trim() : clean
  const headingPart = hashIdx >= 0 ? clean.slice(hashIdx + 1).trim() : ''
  const anchor = headingPart ? `#${slugifyHeading(headingPart)}` : ''

  if (!pagePart) {
    return anchor || '/'
  }

  let rel: string
  if (pagePart.startsWith('./') || pagePart.startsWith('../')) {
    rel = path.posix.normalize(path.posix.join(fileDirRel, pagePart))
  } else {
    rel = path.posix.normalize(pagePart)
  }
  rel = rel.replace(/^\/+/, '').replace(/\.md$/, '')
  if (rel === 'index' || rel === '') return `/${anchor}`
  if (rel.endsWith('/index')) return `/${rel.slice(0, -'index'.length)}${anchor}`
  return `/${rel}${anchor}`
}

function transformInline(line: string, fileDirRel: string): string {
  // 1. Convert Obsidian wikilinks: [[target\|alias]], [[target|alias]], [[target]]
  let out = line.replace(
    /\[\[([^\]|]+?)(?:\\?\|([^\]]+))?\]\]/g,
    (_m, target: string, alias?: string) => {
      const url = resolveWikiTarget(target, fileDirRel)
      const label = (alias ?? target.split('/').pop() ?? target).trim()
      return `[${label}](${url})`
    }
  )

  // 2. Convert relative sibling ../lerobot/... links to pinned GitHub commit URLs
  out = out.replace(
    /\]\(((?:\.\.\/)+)lerobot\/([^)#\s]+)(#[^)\s]*)?\)/g,
    (_m, _dots: string, subpath: string, anchor?: string) => {
      const kind = subpath.endsWith('/') ? 'tree' : 'blob'
      const cleanSub = subpath.replace(/\/+$/, '')
      const hash = anchor ?? ''
      return `](${LEROBOT_GITHUB}/${kind}/${LEROBOT_COMMIT}/${cleanSub}${hash})`
    }
  )

  return out
}

export function transformObsidianMarkdown(code: string, relFilePath: string): string {
  const fileDirRel = path.posix.dirname(relFilePath.replace(/\\/g, '/'))
  const lines = code.split(/\r?\n/)
  const out: string[] = []
  let inFence = false
  let strippedBreadcrumb = false
  let i = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    // Toggle fenced code blocks; leave code fence contents untouched
    if (/^(`{3,}|~{3,})/.test(trimmed)) {
      inFence = !inFence
      out.push(line)
      i++
      continue
    }
    if (inFence) {
      out.push(line)
      i++
      continue
    }

    // Strip the manual Obsidian breadcrumb line right near the top of each page
    if (
      !strippedBreadcrumb &&
      i <= 5 &&
      /^\[\[(?:\.\.\/)*index\|书架\]\]\s*·/.test(trimmed)
    ) {
      strippedBreadcrumb = true
      i++
      continue
    }

    // Convert Obsidian Callouts (> [!NOTE] Title ...) into VitePress containers
    const calloutMatch = line.match(
      /^>\s*\[!(NOTE|WARNING|TIP|IMPORTANT|CAUTION)\](?:\s+(.*))?$/i
    )
    if (calloutMatch) {
      const kindKey = calloutMatch[1].toUpperCase()
      const meta = CALLOUT_MAP[kindKey] ?? { type: 'info', defaultTitle: kindKey }
      const title = (calloutMatch[2] ?? '').trim() || meta.defaultTitle
      const bodyLines: string[] = []
      i++
      while (i < lines.length && /^>/.test(lines[i])) {
        const inner = lines[i].replace(/^>\s?/, '')
        bodyLines.push(transformInline(inner, fileDirRel))
        i++
      }
      out.push(`::: ${meta.type} ${title}`)
      out.push(...bodyLines)
      out.push(':::')
      continue
    }

    out.push(transformInline(line, fileDirRel))
    i++
  }

  return out.join('\n')
}

export function obsidianMarkdownPlugin(rootDir: string): Plugin {
  const absRoot = path.resolve(rootDir)
  return {
    name: 'lerobot-obsidian-markdown',
    enforce: 'pre',
    transform(code, id) {
      const cleanId = id.split('?')[0]
      if (!cleanId.endsWith('.md')) return null
      if (cleanId.includes('/node_modules/') || cleanId.includes('/.vitepress/')) {
        return null
      }
      const rel = path.relative(absRoot, cleanId).replace(/\\/g, '/')
      if (rel.startsWith('..') || rel.startsWith('.agents/')) return null
      return transformObsidianMarkdown(code, rel)
    },
  }
}
