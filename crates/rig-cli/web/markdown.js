// What ui/markdown.js makes of a text, without a browser, and that no text keeps it
// busy: the work grows with the length and no faster.
import { called, render } from './ui/markdown.js'

/** As little of a document as that needs. */
const node = tag => ({ tag, children: [], append(...more) { this.children.push(...more) } })
globalThis.document = { createElement: node }
const made = source => { const root = node(''); render(root, source); return root }
/** `<tag text>` for each element, and text as it is. */
const shown = it => typeof it === 'string' ? it : `<${it.tag} ${it.textContent ?? it.children.map(shown).join('')}>`
const drawn = source => made(source).children.map(shown).join('')

const MARKS = {
  'a `b` **c** d': '<p a <code b> <strong c> d>',
  '**a `b`** and ``c ` d``': '<p <strong a <code b>> and <code c ` d>>',
  'a `b\nc` **d\ne**': '<p a `b\nc` **d\ne**>',
  'one ` and **two': '<p one ` and **two>',
  '[a](https://b.c/d) [e](f) [g] h[1](2)': '<p <a a (https://b.c/d)> [e](f) [g] h[1](2)>',
  '[a](http:) [b](https://c d)': '<p [a](http:) [b](https://c d)>',
  '**`a` `b`** `c`': '<p <strong <code a> <code b>> <code c>>',
  '*a* and *b **c*** d': '<p <em a> and *b <strong c>* d>',
  '*a `b` **c** d* e': '<p <em a <code b> <strong c> d> e>',
  '2*3*4 *.rs *args, **kw a * b * c': '<p 2*3*4 *.rs *args, **kw a * b * c>',
  '# A `b`': '<h1 A <code b>>',
  '- a\n- **b**': '<ul <li a><li <strong b>>>',
  '```js\n`a` **b**\n```\nc': '<pre <code `a` **b**>><p c>',
  '<b>a</b>': '<p <b>a</b>>',
}
const BITS = ['`', '``', '`x ', '``` x ', '**', '**x ', '***', '*', '[', '[x', '[x]', '[x](', '[x](http:', '[x](https://y', '](', ')', '# ', '#', ' ', '- ', '1', '1. ', '~~~', '```', '\n', '\n- ', '\u2028', '\r', 'x']

const CALLS = [
  ['shell', '{"command":"./check.sh"}', './check.sh'],
  ['shell', '{"command":"echo \\"a\\"\\nls","cwd":"web","timeout_secs":null}', 'echo "a"\nls (cwd: web)'],
  ['read', '{"path":"a.rs","offset":3}', 'read a.rs (offset: 3)'],
  ['search', '{"path":"src","pattern":"x y"}', 'search x y (path: src)'],
  ['list', '{}', 'list'],
  ['edit', '{"path":"a","edits":[{"old_text":"b","new_text":"c"}]}', 'edit a (proposed edits)'],
  ['edit', '{"path":"a","edits":["b"]}', 'edit a (edits: ["b"])'],
  ['write', '{"path":"a","content":"b"}', 'write a (proposed content)'],
  ['shell', '{"command":"./che', 'shell {"command":"./che'],
  ['odd', '[1]', 'odd [1]'],
]

/** What is wrong, or null. */
export function wrong() {
  for (const [source, wanted] of Object.entries(MARKS)) if (drawn(source) !== wanted) return `${JSON.stringify(source)} is ${drawn(source)}, not ${wanted}`
  for (const [tool, args, wanted] of CALLS) {
    const { label } = called(tool, args)
    if (label !== wanted) return `${tool} ${args} is ${label}, not ${wanted}`
  }
  const long = Array.from({ length: 1203 }, (_, i) => `line ${i}`).join('\n')
  if (drawn(`\`\`\`\n${long}\n\`\`\``).replaceAll(/<\/?(pre|code|div)? ?|>/g, '') !== long) return 'a long block of code is not what it was'
  // Each alone and after each other one, and with an end that fits none of them.
  const all = BITS.flatMap(one => ['', ...BITS].map(other => [one, other]))
  for (const [one, other] of all) for (const source of [`${other.repeat(one ? 20_000 / (other.length || 1) : 0)}${one.repeat(40_000 / one.length)}\u2028 end`, `${one}${other}`.repeat(40_000 / (one.length + other.length))]) {
    const from = performance.now()
    made(source)
    const ms = performance.now() - from
    if (ms > 1000) return `${Math.round(ms)} ms for ${source.length} letters of ${JSON.stringify([other, one])}`
  }
  return null
}
