// Markdown as DOM nodes. Text from a model only ever becomes text: nothing
// here parses HTML.

import { all } from './code.js'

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
  const [strike, line, weight, close, stop, stress] = [/~~/g, /\n/g, /\*\*/g, /\]/g, /[\s)]/g, /(?<=[^\s*])\*(?![\w*])/g].map(what => next(text, what))
  /** The places of the marks of code, by how many there are in a row. */
  const marks = new Map()
  for (const { 0: { length }, index } of text.matchAll(/`+/g)) { if (!marks.has(length)) marks.set(length, { passed: 0, places: [] }); marks.get(length).places.push(index) }
  const nodes = []
  let at = 0
  const put = (from, to, node) => { nodes.push(text.slice(at, from), node); at = to }
  const begins = /~~|<br *(?:\/ *)?>|`+|\*\*|(?<![\w*])\*(?=[^\s*])|\[/g
  for (let match; (match = begins.exec(text));) {
    const { 0: mark, index } = match
    const from = index + mark.length
    if (mark === '~~') {
      const end = strike(from + 1)
      if (end < line(index)) put(index, end + 2, element('del', {}, ...inline(text.slice(from, end), weighs)))
    } else if (mark.startsWith('<')) put(index, from, element('br'))
    else if (mark[0] === '`') {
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

const fence = /^ *(```+|~~~+)/
const heading = /^ {0,3}(#{1,6})(?: +|$)/
const quote = /^ {0,3}> ?/
const item = /^( {0,3})([-*+]|\d{1,9}[.)]) +/
const rule = /^ {0,3}([-*_]) *(?:\1 *){2,}$/
const starts = line => [fence, heading, quote, rule, item].some(pattern => pattern.test(line))
const cells = line => line.trim().replace(/^\||(?<!\\)\|$/g, '').split(/(?<!\\)\|/).map(cell => cell.trim().replaceAll('\\|', '|'))

function table(lines, at) {
  if (!lines[at].includes('|') || !/^ *\|? *:?-/.test(lines[at + 1])) return
  const head = cells(lines[at])
  const widths = cells(lines[at + 1])
  if (head.length !== widths.length || !widths.every(cell => /^:?-+:?$/.test(cell))) return
  const align = widths.map(cell => cell.endsWith(':') ? cell.startsWith(':') ? 'center' : 'right' : 'left')
  const row = (tag, values) => {
    const tr = element('tr')
    for (const [i, value] of values.entries()) tr.append(element(tag, { className: align[i] ?? 'left' }, ...inline(value)))
    return tr
  }
  const body = element('tbody')
  at += 2
  while (lines[at]?.includes('|') && !starts(lines[at])) body.append(row('td', cells(lines[at++])))
  return [element('table', {}, element('thead', {}, row('th', head)), body), at]
}

/** Strip one container at a time. Bound nesting even for an unfinished, untrusted answer. */
function blocks(lines, depth = 0) {
  if (depth >= 32) return [element('p', { textContent: lines.join('\n') })]
  const found = []
  let at = 0
  while (at < lines.length) {
    const line = lines[at]
    const mark = fence.exec(line)?.[1]
    const title = heading.exec(line)
    const first = item.exec(line)
    const grid = table(lines, at)
    if (!line.trim()) at++
    else if (mark) {
      const start = ++at
      const closes = new RegExp(`^ *${mark[0]}{${mark.length},} *$`)
      while (at < lines.length && !closes.test(lines[at])) at++
      const code = element('code', {}, ...lined(lines.slice(start, at).join('\n')))
      const named = /^ *(?:`+|~+) *\{?\.?([^\s,}`]+)/.exec(line)?.[1]
      if (named) all(code, named)
      found.push(element('pre', {}, code))
      at++
    } else if (title) {
      found.push(element(`h${title[1].length}`, {}, ...inline(line.slice(title[0].length).trimEnd().replace(/(?<! ) +#+$/, ''))))
      at++
    } else if (quote.test(line)) {
      const inside = []
      while (quote.test(lines[at])) inside.push(lines[at++].replace(quote, ''))
      found.push(element('blockquote', {}, ...blocks(inside, depth + 1)))
    } else if (rule.test(line)) {
      found.push(element('hr'))
      at++
    } else if (grid) {
      found.push(grid[0])
      at = grid[1]
    } else if (first) {
      const start = parseInt(first[2], 10)
      const list = Number.isNaN(start) ? element('ul') : element('ol', { start })
      for (let match; (match = item.exec(lines[at])) && match[2].at(-1) === first[2].at(-1) && !rule.test(lines[at]);) {
        const indent = match[0].length
        const inside = [lines[at++].slice(indent)]
        while (at < lines.length) {
          if (lines[at].startsWith(' '.repeat(indent))) inside.push(lines[at++].slice(indent))
          else if (lines[at].trim() && !starts(lines[at])) inside.push(lines[at++])
          else break
        }
        const task = /^\[([ xX])\] +/.exec(inside[0])
        const li = element('li')
        if (task) {
          li.append(element('input', { type: 'checkbox', disabled: true, checked: task[1] !== ' ' }), ' ')
          inside[0] = inside[0].slice(task[0].length)
        }
        if (inside.length === 1 && !starts(inside[0])) li.append(...inline(inside[0]))
        else li.append(...blocks(inside, depth + 1))
        list.append(li)
      }
      found.push(list)
    } else {
      const start = at++
      while (lines[at]?.trim() && !starts(lines[at])) at++
      found.push(element('p', {}, ...inline(lines.slice(start, at).join('\n'))))
    }
  }
  return found
}

/** Shows `source` in `node`. */
export function render(node, source) {
  for (const block of blocks(source.split(/\r?\n/))) node.append(block)
}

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
