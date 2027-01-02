// Markdown as DOM nodes. Text from a model only ever becomes text: nothing
// here parses HTML.

export const element = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props)
  node.append(...children)
  return node
}

const LINES = 500
/** A text whose lines stay as they are, in boxes of some hundred lines. Once a word in a box is written from right to left, Firefox takes longer for each line break the more there are in it. */
export function lined(text) {
  const lines = text.split('\n')
  if (lines.length <= LINES) return [text]
  return Array.from({ length: Math.ceil(lines.length / LINES) }, (_, i) => element('div', { textContent: lines.slice(i * LINES, (i + 1) * LINES).join('\n') + ((i + 1) * LINES < lines.length ? '\n' : '') }))
}

/** Where `what` comes next, from a place on. The places asked for only grow, so all the answers together read the text once: a text can hold anything, and must not keep the page busy. */
function next(text, what) {
  let found = -1
  return at => {
    if (found < at) { what.lastIndex = at; found = what.exec(text)?.index ?? Infinity }
    return found
  }
}

/** `code`, **weight**, *stress* and [links](https://a.b), each on one line but for the words of a link. Code ends with as many marks as it began with. */
function inline(text, weighs = true) {
  const [line, weight, close, stop, stress] = [/\n/g, /\*\*/g, /\]/g, /[\s)]/g, /(?<=[^\s*])\*(?![\w*])/g].map(what => next(text, what))
  /** The places of the marks of code, by how many there are in a row. */
  const marks = new Map()
  for (const { 0: { length }, index } of text.matchAll(/`+/g)) { if (!marks.has(length)) marks.set(length, { passed: 0, places: [] }); marks.get(length).places.push(index) }
  const nodes = []
  let at = 0
  const put = (from, to, node) => { nodes.push(text.slice(at, from), node); at = to }
  const begins = /`+|\*\*|(?<![\w*])\*(?=[^\s*])|\[/g
  for (let match; (match = begins.exec(text));) {
    const { 0: mark, index } = match
    const from = index + mark.length
    if (mark[0] === '`') {
      const same = marks.get(mark.length)
      while (same.places[same.passed] <= index) same.passed++
      const end = same.places[same.passed] ?? Infinity
      if (end < line(index)) put(index, end + mark.length, element('code', { textContent: text.slice(from, end) }))
    } else if (mark === '**' && weighs) {
      const end = weight(from + 1)
      if (end < line(index)) put(index, end + 2, element('strong', {}, ...inline(text.slice(from, end), false)))
    } else if (mark === '*') {
      const end = stress(from)
      if (end < line(index)) put(index, end + 1, element('em', {}, ...inline(text.slice(from, end), weighs)))
    } else if (mark === '[') {
      const label = close(from)
      const address = label + 2
      if (label === from || text[label + 1] !== '(' || !/^https?:[^\s)]/.test(text.slice(address, address + 7))) continue
      const end = stop(address)
      if (text[end] === ')') { const link = text.slice(address, end); put(index, end + 1, element('a', { title: link, textContent: `${text.slice(from, label)} (${link})` })) }
    }
    if (at > index) begins.lastIndex = at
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
    return element('pre', {}, element('code', {}, ...lined(lines.slice(1, closed ? -1 : undefined).join('\n'))))
  }
  const heading = /^(#{1,4}) +/.exec(lines[0])
  if (heading && lines.length === 1) return element(`h${heading[1].length}`, {}, ...inline(block.slice(heading[0].length)))
  if (/^ *([-*+]|\d+[.)]) /.test(lines[0])) {
    const items = block.split(/\n(?= *(?:[-*+]|\d+[.)]) )/)
    const list = element(/^ *\d/.test(lines[0]) ? 'ol' : 'ul')
    list.append(...items.map(item => element('li', {}, ...inline(item.replace(/^ *([-*+]|\d+[.)]) +/, '')))))
    return list
  }
  return element('p', {}, ...inline(block))
}

/** Shows `source` in `node`. */
export const render = (node, source) => node.append(...blocks(source).map(draw))

/** What a tool was told to do, as a person would say it: a command as it is, else the tool and what it is for, and then the rest. `args` is JSON, unless it was shortened. */
export function called(tool, args) {
  let given = null
  try { given = JSON.parse(args) } catch { /* shortened, and shown as it came */ }
  if (Object(given) !== given || Array.isArray(given)) return `${tool} ${args}`.trim()
  const main = ['command', 'pattern', 'path'].find(name => typeof given[name] === 'string')
  // These are arguments, not a record of what was applied. Keep options such as replace_all.
  const proposal = proposed(given)
  const plain = value => typeof value === 'string' ? value : JSON.stringify(value)
  const rest = Object.entries(given).filter(([name, value]) => name !== main && value !== null && name !== proposal).map(([name, value]) => `${name}: ${plain(value)}`)
  if (proposal === 'edits') given.edits.forEach(({ old_text, new_text, ...options }, i) => {
    if (Object.keys(options).length) rest.push(`edit ${i + 1}: ${plain(options)}`)
  })
  if (proposal) rest.push(`proposed ${proposal}`)
  return [main === 'command' ? '' : tool, given[main], rest.length ? `(${rest.join(', ')})` : ''].filter(Boolean).join(' ')
}

function proposed(given) {
  if (typeof given?.path !== 'string') return
  const { edits, content } = given
  if (Array.isArray(edits) && edits.length && edits.every(one => typeof one?.old_text === 'string' && typeof one.new_text === 'string' && (one.old_text || one.new_text))) return 'edits'
  if (typeof content === 'string' && content) return 'content'
}

/** The lines that an edit takes out and puts in, each with its sign, or that a new file has. */
export function changes(args) {
  let given
  try { given = JSON.parse(args) } catch { return [] }
  const lines = (sign, text) => text ? text.split('\n').map(line => [sign, line]) : []
  switch (proposed(given)) {
    case 'edits': return given.edits.flatMap(one => [...lines('-', one.old_text), ...lines('+', one.new_text)])
    case 'content': return lines('+', given.content)
    default: return []
  }
}
