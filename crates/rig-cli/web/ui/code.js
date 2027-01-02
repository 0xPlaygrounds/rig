// Code in color. Rig says what each piece is, with the grammars of the terminal, and the
// colors are laid over the text, so the text stays one plain text to select and copy.
// Only what is near the eye is asked for and colored. A text that grows keeps the colors
// it had until the new ones are there. ::highlight(...) in style.css has the colors.

const KINDS = ['comment', 'string', 'escape', 'number', 'constant', 'keyword', 'operator', 'type', 'function', 'macro', 'attribute', 'property', 'parameter', 'tag']
const LONGEST = 400_000
/** Answers that are kept, the newest last: `named\ntext` and its pieces. */
const known = new Map()
const jobs = new WeakMap()
/** Jobs that wait for an answer, and how many questions are on their way. */
const waits = new Set()
const asked = new Map()
let count = 0
let send = null
let eye = null

/** `to` sends a message to Rig. Without it, as in a test without a browser, nothing is colored. */
export function start(to) {
  if (!globalThis.CSS?.highlights || !globalThis.IntersectionObserver) return
  send = to
  eye = new IntersectionObserver(seen => {
    for (const { target, isIntersecting } of seen) {
      const job = jobs.get(target)
      if (!job) continue
      if (!target.isConnected) { clear(job); waits.delete(job); eye.unobserve(target) }
      else if (!isIntersecting) { clear(job); waits.delete(job) }
      else if (!job.whole) color(job)
    }
  }, { rootMargin: '600px' })
}

const light = name => CSS.highlights.get(name) ?? CSS.highlights.set(name, new Highlight()).get(name)
function clear(job) { for (const [name, range] of job.ranges.splice(0)) light(name).delete(range); job.whole = false }
function lay(job, name, from, to) {
  for (const [node, start] of job.spots) {
    const [a, b] = [Math.max(from - start, 0), Math.min(to - start, node.length)]
    if (start >= to) break
    if (a >= b) continue
    const range = new StaticRange({ startContainer: node, startOffset: a, endContainer: node, endOffset: b })
    light(name).add(range)
    job.ranges.push([name, range])
  }
}
function put(job, pieces, upto = Infinity) {
  clear(job)
  // Pieces come in order, so those before the job's own part are passed by once.
  const [first, last] = [job.spots[0], job.spots.at(-1)]
  for (const [from, to, kind] of pieces) {
    if (to > upto || from >= last[1] + last[0].length) break
    if (to > first[1]) lay(job, KINDS[kind], from, to)
  }
  for (const [name, from, to] of job.marks) lay(job, name, from, to)
}

function color(job) {
  const key = `${job.named}\n${job.text}`
  const pieces = known.get(key)
  if (pieces) { known.delete(key); known.set(key, pieces); put(job, pieces); job.whole = true; return }
  early(job)
  waits.add(job)
  ask()
}
/** The colors of what the text was a moment ago, while it grows. */
function early(job) {
  for (const [key, pieces] of [...known].slice(-12).reverse()) {
    const had = key.length - job.named.length - 1
    if (had > 20 && had <= job.text.length && key.startsWith(`${job.named}\n`) && job.text.startsWith(key.slice(job.named.length + 1))) return put(job, pieces, had)
  }
  if (job.marks.length) put(job, [])
}
function ask() {
  for (const job of [...waits].reverse()) {
    if (asked.size >= 3) return
    waits.delete(job)
    const key = `${job.named}\n${job.text}`
    if ([...asked.values()].some(it => it.key === key && it.jobs.push(job))) continue
    const id = ++count
    asked.set(id, { key, jobs: [job] })
    send({ t: 'paint', id, named: job.named, text: job.text })
    // Rig may be away. Nobody waits for an answer for ever.
    setTimeout(() => painted({ id, pieces: null }), 4000)
  }
}
/** Rig's answer. */
export function painted({ id, pieces }) {
  const it = asked.get(id)
  if (!asked.delete(id)) return
  if (!pieces) setTimeout(() => { for (const job of it.jobs) if (job.at.isConnected && !job.whole) waits.add(job); ask() }, 2000)
  else {
    known.set(it.key, pieces)
    if (known.size > 300) known.delete(known.keys().next().value)
    for (const job of it.jobs) if (job.at.isConnected) { put(job, pieces); job.whole = true }
  }
  ask()
}

/** Colors in `at` the code `text`, in the language or the file `named`. `spots` are the text nodes that show it, each with where in `text` it begins, and `marks` are [name, from, to] of its own. */
export function paint(at, named, text, spots, marks = []) {
  if (!send || !spots.length || text.length > LONGEST || !(named || marks.length)) return
  const job = { at, named: named ?? '', text, spots, marks, ranges: [], whole: false }
  jobs.set(at, job)
  early(job) // at once, or an answer that grows would flicker
  eye.observe(at)
}
/** The text nodes below `node`, each with where it begins. */
export function spots(node, from = 0) {
  const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT)
  const found = []
  while (walker.nextNode()) { found.push([walker.currentNode, from]); from += walker.currentNode.length }
  return found
}
/** Colors all of `node`, a part of some hundred lines at a time. `length` is how much of it is code. */
export function all(node, named, length = Infinity) {
  if (!send) return
  const text = node.textContent.slice(0, length)
  let from = 0
  for (const part of node.children.length ? node.children : [node]) {
    paint(part, named, text, spots(part, from))
    from += part.textContent.length
  }
}

/** The words of two lines that are not in both, as [from, to] in each, or none if little is the same. */
export function differ(one, other) {
  const words = line => line.match(/\w+|\s+|[^\w\s]/g) ?? []
  const [a, b] = [words(one), words(other)]
  if (a.length * b.length > 40_000) return [[], []]
  const best = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1))
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) best[i][j] = a[i] === b[j] ? best[i + 1][j + 1] + 1 : Math.max(best[i + 1][j], best[i][j + 1])
  if (best[0][0] * 2.5 < Math.max(a.length, b.length)) return [[], []]
  const found = [[], []]
  const at = [0, 0]
  const take = (side, word) => {
    const last = found[side].at(-1)
    if (last?.[1] === at[side]) last[1] += word.length
    else found[side].push([at[side], at[side] + word.length])
    at[side] += word.length
  }
  for (let [i, j] = [0, 0]; i < a.length || j < b.length;) {
    if (i < a.length && j < b.length && a[i] === b[j]) { at[0] += a[i].length; at[1] += b[j].length; i++; j++ }
    else if (j >= b.length || i < a.length && best[i + 1][j] >= best[i][j + 1]) take(0, a[i++])
    else take(1, b[j++])
  }
  return found
}

/** Draws a change: `lines` are [sign, text], the sign one of `-`, `+`, ` `, `@` for what is between, and `f` for the name of a file, which is then that of the code. */
export function change(box, lines, named) {
  let [old, now] = [[], []]
  let sides = null
  const begin = () => { sides = { '-': { text: '', spots: [], marks: [] }, '+': { text: '', spots: [], marks: [] } } }
  /** A run of lines taken out, and the one put in after it, pair in order. */
  const pairs = () => {
    for (let i = 0; i < Math.min(old.length, now.length); i++) {
      const found = differ(old[i].line, now[i].line)
      for (const [side, name, its] of [['-', 'was', old[i]], ['+', 'now', now[i]]]) for (const [from, to] of found[side === '-' ? 0 : 1]) sides[side].marks.push([name, its.from + from, its.from + to])
    }
    ;[old, now] = [[], []]
  }
  let part = null
  const end = () => {
    if (!part) return
    pairs()
    for (const side of ['-', '+']) if (sides[side].spots.length) paint(side === '-' ? part.firstChild : part, named, sides[side].text, sides[side].spots, sides[side].marks)
    part = null
  }
  for (const [sign, line] of lines) {
    if (sign === '@' || sign === 'f') {
      end()
      if (sign === 'f') named = line
      box.append(Object.assign(document.createElement('div'), { className: sign === 'f' ? 'file' : 'between', textContent: `${line}\n` }))
      continue
    }
    if (!part) { part = document.createElement('div'); part.append(document.createElement('span')); box.append(part); begin() }
    if (sign !== '+' && now.length || sign === ' ') pairs()
    const node = Object.assign(document.createElement('div'), { className: { '-': 'old', '+': 'new', ' ': 'same' }[sign], textContent: `${line}\n` })
    part.append(node)
    // What is the same belongs to both, and is shown as it is now.
    for (const side of sign === ' ' ? ['-', '+'] : [sign]) {
      if (sign !== ' ' || side === '+') sides[side].spots.push([node.firstChild, sides[side].text.length])
      if (sign !== ' ') (side === '-' ? old : now).push({ line, from: sides[side].text.length })
      sides[side].text += `${line}\n`
    }
  }
  end()
}

/** A unified diff as `change` takes it, or null. */
export function unified(text) {
  if (!/^@@ -\d+(,\d+)? \+\d+/m.test(text)) return null
  let inside = false
  return text.replace(/\n$/, '').split('\n').flatMap(line => {
    if (/^@@ /.test(line)) { inside = true; return [['@', line]] }
    if (/^(diff |index |\[exit code)/.test(line)) { inside = false; return [['@', line]] }
    if (!inside && /^--- /.test(line)) return []
    if (!inside && /^\+\+\+ /.test(line)) return [['f', line.slice(4).replace(/^b\//, '').split('\t')[0]]]
    if (inside && /^[-+ ]/.test(line)) return [[line[0], line.slice(1)]]
    return [[inside && line === '' ? ' ' : '@', line]]
  })
}

/** What the output of a tool is written in, and how much of it, when that can be told. */
export function outputOf(tool, given, text) {
  const end = text.search(/\n?\[exit code -?\d+\]\s*$/)
  const length = end < 0 ? text.length : end
  const body = text.slice(0, length)
  if (tool === 'read' && typeof given?.path === 'string') return [given.path, length]
  const shows = typeof given?.command === 'string' && /^\s*(?:cat|head|tail|sed)\b[^|;&<>]*?\s([^\s'"|;&<>]+\.\w+)\s*$/.exec(given.command)
  if (shows) return [shows[1], length]
  if (/^\s*[[{]/.test(body) && body.length < 200_000) try { JSON.parse(body); return ['json', length] } catch { /* it only begins like it */ }
  return null
}
