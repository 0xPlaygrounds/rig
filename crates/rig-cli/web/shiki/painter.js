// What each piece of code is, by Shiki with the grammars of VS Code. It runs in a worker of
// the tab, and pack.sh puts it and all its languages into ../shiki.pack. ui/code.js draws it.
import { createHighlighterCore } from 'shiki/core'
import { createJavaScriptRegexEngine } from 'shiki/engine/javascript'
import { bundledLanguages } from 'shiki/langs'

const KINDS = ['comment', 'string', 'escape', 'number', 'constant', 'keyword', 'operator', 'type', 'function', 'macro', 'attribute', 'property', 'parameter', 'tag']
/** The kinds, and the names that the grammars have for them. The longest name that fits counts, as in an editor. `plain` is code inside something else. */
const SCOPES = {
  plain: ['meta.template.expression', 'meta.embedded', 'source', 'meta.interpolation', 'meta.fstring meta.fstring.python'],
  comment: ['comment', 'punctuation.definition.comment', 'string.quoted.docstring'],
  string: ['string', 'punctuation.definition.string', 'markup.inline.raw', 'variable.parameter.url'],
  escape: ['constant.character.escape', 'constant.other.placeholder', 'punctuation.definition.template-expression', 'punctuation.definition.interpolation', 'constant.character.format.placeholder', 'meta.interpolation punctuation'],
  number: ['constant.numeric', 'keyword.other.unit'],
  constant: ['constant', 'constant.language', 'support.constant', 'variable.other.constant', 'entity.name.type.option'],
  keyword: ['keyword', 'storage', 'storage.type', 'storage.modifier', 'variable.language', 'keyword.operator.new', 'keyword.operator.expression', 'keyword.operator.logical.python', 'keyword.control'],
  operator: ['keyword.operator', 'punctuation.accessor.optional'],
  type: ['entity.name.type', 'entity.name.class', 'entity.name.namespace', 'support.type', 'support.class', 'entity.other.inherited-class', 'storage.type.primitive', 'storage.type.numeric', 'support.type.python', 'entity.name.section.toml', 'entity.name.section.group-title', 'new.expr entity.name.function', 'entity.name.type.parameter'],
  function: ['entity.name.function', 'support.function', 'entity.name.command', 'markup.heading', 'entity.name.section', 'meta.function-call.generic'],
  macro: ['entity.name.function.macro', 'entity.name.function.preprocessor'],
  attribute: ['meta.attribute.rust', 'meta.attribute.rust entity.name.type', 'meta.attribute.rust entity.name.function', 'entity.other.attribute-name', 'meta.decorator', 'entity.name.function.decorator', 'punctuation.definition.attribute'],
  property: ['support.type.property-name', 'variable.other.property', 'variable.object.property', 'meta.object-literal.key', 'entity.name.tag.yaml', 'support.type.property-name.json', 'variable.other.key', 'variable.css', 'variable.other.member', 'meta.member.access meta.attribute'],
  parameter: ['variable.parameter', 'punctuation.definition.lifetime', 'entity.name.type.lifetime', 'variable.other.normal.shell', 'punctuation.definition.variable', 'constant.other.option'],
  tag: ['entity.name.tag'],
}
const color = kind => kind === 'plain' ? '#ffffff' : `#0000${(KINDS.indexOf(kind) + 1).toString(16).padStart(2, '0')}`
const theme = { name: 'kinds', type: 'dark', colors: { 'editor.foreground': '#ffffff', 'editor.background': '#000000' }, tokenColors: Object.entries(SCOPES).map(([kind, scope]) => ({ scope, settings: { foreground: color(kind) } })) }

let made = null
const core = () => made ??= createHighlighterCore({ themes: [theme], langs: [], engine: createJavaScriptRegexEngine({ forgiving: true }) })
const loaded = new Map()
/** Endings and names of files that are no name of a language. */
const ALSO = { lock: 'toml', h: 'c', hpp: 'cpp', htm: 'html', jsonl: 'json', svg: 'xml', txt: null, makefile: 'make', dockerfile: 'docker', '.bashrc': 'bash', '.zshrc': 'zsh', '.profile': 'bash', 'package-lock.json': 'json', patch: 'diff' }
async function language(named) {
  const file = named.trim().toLowerCase().split('/').at(-1)
  const lang = [file, file.split('.').at(-1)].map(it => it in ALSO ? ALSO[it] : it).find(it => it && Object.hasOwn(bundledLanguages, it))
  if (!lang) return null
  const it = await core()
  if (!loaded.has(lang)) loaded.set(lang, it.loadLanguage(bundledLanguages[lang]))
  await loaded.get(lang)
  return lang
}
const pieces = (lines, from = 0) => {
  const all = []
  for (const token of lines.flat()) {
    const kind = token.color?.startsWith('#0000') ? parseInt(token.color.slice(5), 16) - 1 : -1
    if (kind < 0 || !token.content.trim()) continue
    const [a, b] = [from + token.offset, from + token.offset + token.content.length]
    const last = all.at(-1)
    if (last && last[1] === a && last[2] === kind) last[1] = b; else all.push([a, b, kind])
  }
  return all
}
/** Texts painted lately, so that one that streams is gone on with. */
const KEPT = []
/** The pieces of `text` as [from, to, kind]; none in a language that nobody knows. */
export async function paint(named, text) {
  const lang = await language(named)
  if (!lang) return []
  const it = await core()
  const at = KEPT.findLastIndex(old => old.lang === lang && text.startsWith(old.done))
  const old = at < 0 ? { lang, done: '', pieces: [], state: undefined } : KEPT.splice(at, 1)[0]
  const end = text.lastIndexOf('\n') + 1
  const options = state => ({ lang, theme: 'kinds', ...state ? { grammarState: state } : {} })
  let [state, all] = [old.state, old.pieces]
  if (end > old.done.length) {
    const part = text.slice(old.done.length, end - 1)
    const lines = it.codeToTokensBase(part, options(state))
    all = [...all, ...pieces(lines, old.done.length)]
    state = it.getLastGrammarState(lines) ?? state
  }
  KEPT.push({ lang, done: text.slice(0, end), pieces: all, state })
  if (KEPT.length > 8) KEPT.shift()
  return end < text.length ? [...all, ...pieces(it.codeToTokensBase(text.slice(end), options(state)), end)] : all
}
// One after another, as each goes on from the one before.
let line = Promise.resolve()
globalThis.onmessage = ({ data: { id, named, text } }) => {
  line = line.then(() => paint(named, text)).then(pieces => postMessage({ id, pieces }), error => { console.error(error); postMessage({ id, pieces: [] }) })
}
