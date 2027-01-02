// Markdown as DOM nodes. Text from a model only ever becomes text: nothing
// here parses HTML.

export const element = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props)
  node.append(...children)
  return node
}

const INLINE = /(`+)(.+?)\1|\*\*(.+?)\*\*|\[([^\]]+)\]\((https?:[^\s)]+)\)/g

function inline(text) {
  const nodes = []
  let at = 0
  for (const match of text.matchAll(INLINE)) {
    const [whole, , code, bold, label, link] = match
    nodes.push(text.slice(at, match.index))
    if (code !== undefined) nodes.push(element('code', { textContent: code }))
    else if (bold !== undefined) nodes.push(element('strong', {}, ...inline(bold)))
    else nodes.push(element('a', { title: link, textContent: `${label} (${link})` }))
    at = match.index + whole.length
  }
  nodes.push(text.slice(at))
  return nodes
}

/** The source cut into blocks: a fence with all in it, or lines up to an empty one. */
function blocks(source) {
  const found = []
  let block = []
  let fence = null
  const end = () => { if (block.length) found.push(block.join('\n')); block = [] }
  for (const line of source.split('\n')) {
    const mark = /^ *(```+|~~~+)/.exec(line)?.[1]
    if (fence) {
      block.push(line)
      if (mark?.startsWith(fence)) { fence = null; end() }
    } else if (mark) {
      end()
      fence = mark
      block.push(line)
    } else if (line.trim()) block.push(line)
    else end()
  }
  end()
  return found
}

function draw(block) {
  const lines = block.split('\n')
  if (/^ *(```|~~~)/.test(block)) {
    const closed = lines.length > 1 && /^ *(```|~~~)/.test(lines.at(-1))
    return element('pre', {}, element('code', { textContent: lines.slice(1, closed ? -1 : undefined).join('\n') }))
  }
  const heading = /^(#{1,4}) +(.*)$/.exec(lines[0])
  if (heading && lines.length === 1) return element(`h${heading[1].length}`, {}, ...inline(heading[2]))
  if (/^ *([-*+]|\d+[.)]) /.test(lines[0])) {
    const items = block.split(/\n(?= *(?:[-*+]|\d+[.)]) )/)
    const list = element(/^ *\d/.test(lines[0]) ? 'ol' : 'ul')
    list.append(...items.map(item => element('li', {}, ...inline(item.replace(/^ *([-*+]|\d+[.)]) +/, '')))))
    return list
  }
  return element('p', {}, ...inline(block))
}

const drawn = new WeakMap()

/** Shows `source` in `node`. Blocks that are as they were stay, so a growing answer costs only its last one. */
export function render(node, source) {
  const next = blocks(source)
  const last = drawn.get(node) ?? []
  let same = 0
  while (same < next.length && next[same] === last[same]) same++
  while (node.childNodes.length > same) node.lastChild.remove()
  node.append(...next.slice(same).map(draw))
  drawn.set(node, next)
}
