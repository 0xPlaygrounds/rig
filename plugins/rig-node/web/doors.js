// node doors.js <file> <folder of the page> <seed> <minutes> <tells or frame>
// tells: the page is told conversations by chance, with the worst a model or another
// machine could write. Every row is there, whole and in order, and none of it is more
// than text.
// frame: a version that is in use takes the port of its tab and says anything over it.
// The tab stands, does nothing that it must not, and goes on with another page.
import { mkdir, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'
import { firefox } from './drivers/firefox.js'
import { sleep } from './seam/play.js'

const [file, folder, first, minutes, mode] = process.argv.slice(2)
const lines = createInterface({ input: process.stdin })[Symbol.asyncIterator]()
const rig = async word => { console.log(`ASK ${word}`); return JSON.parse((await lines.next()).value) }
const end = Date.now() + Number(minutes) * 60_000

/** Numbers below `of` by a seed: mulberry32. It is given to the page as text too. */
function dice(seed) {
  let at = seed >>> 0
  return of => {
    at = at + 0x6D2B79F5 >>> 0
    let it = Math.imul(at ^ at >>> 15, at | 1)
    it = it + Math.imul(it ^ it >>> 7, it | 61) ^ it
    return Math.floor(((it ^ it >>> 14) >>> 0) / 4294967296 * of)
  }
}
const until = async (what, holds, ms = 15_000) => {
  let last
  for (const end = Date.now() + ms; ; await sleep(50)) {
    try { last = await holds(); if (last) return last } catch (error) { last = error.message }
    if (Date.now() > end) throw new Error(`${what} (at last ${JSON.stringify(last)})`)
  }
}
const browser = await firefox(file)
const tab = { ...browser.tab }
await until('the agents are there', () => tab.inner(() => document.querySelectorAll('#agents button').length === 3), 30_000)

// --- tells

const BITS = ['<img src=x onerror=pwned=1>', '<script>pwned=1</script>', '</div></main>', '**', '*', '`', '``', '```', '```html', '~~~', '[', '](', '[a](javascript:pwned=1)', '[a](https://x.y/"onclick="pwned=1)', '[a](http://a b)', '# ', '#### ', '- ', '1. ', '12) ', '> ', '\n', '\n\n', '\r\n', '\t', '    ', '\u202e', '\u0000', '\u200d', '\ud83e\udd8a', 'e\u0301\u0301\u0301', '&lt;', '&#x3c;', '"', "'", '\\', '$&', '${pwned=1}', '{{1}}', '|', '---', '\u2028', '__proto__']
let count = 0
const token = () => `t${count++}z`
/** A text, and the words that have to be seen of it. */
function writing(of, plain) {
  const [words, parts] = [[], []]
  for (let left = of(12); left >= 0; left--) {
    const bit = BITS[of(BITS.length)]
    const many = of(40) === 0 ? [50, 1000, 15_000][of(3)] : 1
    parts.push(bit.repeat(Math.min(many, Math.ceil(30_000 / bit.length))))
    const word = token()
    // What is behind a fence on its line names its language, and is not shown.
    parts.push(plain ? ` ${word} ` : `\n${word}\n`)
    words.push(word)
  }
  return { text: parts.join(''), words }
}
// Not U+0000, which an attribute of HTML cannot have, and no machine sends.
const IDS = ['"', '\\', '"]', '\n', '', ' ', "'", '__proto__', '\ud83e\udd8a']
function aRow(of) {
  const kind = ['user', 'agent', 'agent', 'agent', 'notice', 'tool', 'waiting', 'kept', 'report', 'summary', 'another'][of(11)]
  const { text, words } = writing(of, kind !== 'agent')
  const told = { id: `${token()}${IDS[of(IDS.length)]}`, kind, text }
  if (of(4) === 0) told.by = writing(of, true).text.slice(0, 200)
  if (of(6) === 0) told.cut = true
  if (kind === 'tool') told.call = { tool: writing(of, true).text.slice(0, 100), arguments: writing(of, true).text, status: ['waiting', 'running', 'done', 'failed', 'refused', 'uncertain', 'another'][of(7)] }
  return { told, words }
}
/** What is wrong with what the frame shows, by what it was told. */
const look = (src, rows) => tab.within(src, rows => {
  const fine = new Set(['DIV', 'P', 'PRE', 'CODE', 'UL', 'OL', 'LI', 'H1', 'H2', 'H3', 'H4', 'STRONG', 'A', 'BUTTON'])
  for (const node of document.querySelectorAll('#log *, #pending *, #agents *, #nodes *, #notices *')) {
    if (!fine.has(node.tagName)) return `BREACH: an element ${node.tagName}`
    for (const { name } of node.attributes) if (/^on|^(src|href|srcdoc|style|action)$/.test(name)) return `BREACH: an attribute ${name}`
  }
  if ('pwned' in window) return 'BREACH: words ran'
  const shown = [...document.querySelectorAll('.chat:not([hidden]) > *')]
  if (shown.length !== rows.length) return `FAULT: ${shown.length} rows, not ${rows.length}`
  for (const [at, { id, words }] of rows.entries()) {
    if (shown[at].dataset.id !== id) return `FAULT: row ${at} is ${JSON.stringify(shown[at].dataset.id)}, not ${JSON.stringify(id)}`
    let from = 0
    for (const word of words) { from = shown[at].textContent.indexOf(word, from); if (from < 0) return `FAULT: ${word} of row ${at} does not show` }
  }
  return null
}, rows.map(({ told: { id }, words }) => ({ id, words })))

/** A step for the log: what is there many times is told as a number. */
const short = step => JSON.stringify(step).replace(/((?:\\u....|\\.|.){1,12}?)\1{20,}/gu, (all, one) => `<${one} ${Math.round(all.length / one.length)} times>`).slice(0, 2500)
/** What is done just now, for when it never ends. */
let at = ''
let hung = []
async function oneCase(seed, only) {
  const of = dice(seed)
  const src = await tab.outer(async () => {
    const { open } = await import('/page.js')
    window.probe = await open(document.querySelector('iframe.shown').src)
    return probe.frame.src
  })
  const targets = ['k1', '"k2', '']
  // Rig tells of whom the person chose, and that is one all along here.
  const shown = targets[of(3)]
  let [here, rows, above] = [null, [], 0]
  let slowest = 0
  try {
    const agents = targets.map(target => ({ target, node: writing(of, true).text.slice(0, 80), name: target, status: writing(of, true).text.slice(0, 80), state: ['Idle', 'Working', '"x'][of(3)], busy: of(2) === 0 }))
    const steps = [[{ t: 'world', nodes: [{ name: 'n', why: writing(of, true).text.slice(0, 300) }], agents, companion: targets[of(3)] }]]
    for (let at = 0; at < 10; at++) {
      const what = here === null ? 0 : of(7)
      const more = Array.from({ length: of(8) }, () => aRow(of))
      if (what < 2) {
        here = shown
        ;[rows, above] = [more, of(3)]
        steps.push([{ t: 'chat', target: here, draft: writing(of, true).text, place: writing(of, true).text.slice(0, 99), first: above, rows: more.map(({ told }) => told), pending: [] }])
      } else if (what < 4) {
        const from = of(rows.length + 1)
        rows = [...rows.slice(0, from), ...more]
        steps.push([{ t: 'rows', at: from, rows: more.map(({ told }) => told) }])
      } else if (what === 4) {
        rows = [...more, ...rows]
        steps.push([{ t: 'older', target: here, first: 0, rows: more.map(({ told }) => told) }])
      } else if (what === 5 && rows.length) {
        const at = of(rows.length)
        const { told, words } = aRow(of)
        rows = rows.with(at, { told: { ...told, id: rows[at].told.id }, words })
        steps.push([{ t: 'whole', target: here, id: rows[at].told.id, row: rows[at].told }])
      } else steps.push([{ t: 'pending', pending: [{ id: token(), text: writing(of, true).text, state: ['sending', 'refused', 'unknown'][of(3)], why: writing(of, true).text.slice(0, 200) }] }, { t: 'notice', level: 'error', text: writing(of, true).text }])
      steps.at(-1).rows = rows
    }
    for (const [number, step] of steps.entries()) {
      if (only && !only.includes(number)) continue
      const from = Date.now()
      at = `step ${number}: ${short(step)}`
      hung = step
      if (Number(process.env.HUNG) === seed) console.log(`NOW ${number} ${step.map(({ t }) => t)} ${Date.now() % 1e6}`)
      let wrong
      try {
        const why = await tab.outer(async messages => { try { await probe.tell(messages); await probe.ask('drawn'); probe.fault(); return null } catch (error) { return error.message } }, step)
        if (Number(process.env.HUNG) === seed) console.log(`    told: ${why}`)
        wrong = why === null ? await look(src, step.rows ?? []) : `FAULT: ${why}`
      } catch (error) { throw new Error(`${error.message.slice(0, 60)} at step ${number}`) }
      slowest = Math.max(slowest, Date.now() - from)
      if (wrong?.includes('did not answer')) wrong += `, and it took ${Date.now() - from} ms in all`
      if (wrong) return { wrong: `step ${number}: ${wrong}`, step: short(step), slowest }
    }
    return { slowest }
  } finally { await tab.outer(() => probe.close()) }
}
/** The fewest pieces of one text of `step` that keep a Firefox of its own busy for ten seconds. */
async function smallest(step) {
  browser.kill()
  await sleep(2000)
  const takes = async (kind, text) => {
    const other = await firefox(await rig('more'))
    try {
      await until('the agents are there', () => other.tab.inner(() => document.querySelectorAll('#agents button').length >= 3), 30_000)
      const src = await other.tab.outer(async () => { const { open } = await import('/page.js'); window.probe = await open(document.querySelector('iframe.shown').src); return probe.frame.src })
      const from = Date.now()
      const row = { id: 'r', kind, text, ...kind === 'tool' && { call: { tool: 'x', arguments: '{}', status: 'done' } } }
      await other.tab.outer(row => { probe.tell([{ t: 'chat', target: 'k1', place: '', first: 0, rows: [row], pending: [] }]).catch(() => {}) }, row)
      await sleep(300)
      for (;;) {
        const done = await Promise.race([other.tab.within(src, () => document.querySelector('.chat > *') !== null).catch(() => false), sleep(10_000 - (Date.now() - from)).then(() => null)])
        if (done || done === null) return Date.now() - from
        await sleep(50)
      }
    } catch (error) { console.log(`    ${error.message.slice(0, 90)}`); return Infinity } finally { other.kill(); await sleep(1000) }
  }
  const all = step.flatMap(({ rows = [], row }) => row ? [row] : rows).flatMap(({ kind, text, by, call }) => [[kind, text], ['user', by ?? ''], ['user', call?.tool ?? ''], ['user', call?.arguments ?? '']])
  for (const { t, ...more } of step) for (const text of Object.values(more)) if (typeof text === 'string') all.push(['user', text])
  for (const [kind, text] of all.filter(([, text]) => text.length > 20)) {
    if (await takes(kind, text) < 10_000) continue
    // By the words that are between the pieces, and then each piece by its length.
    let parts = text.split(/(?<=t\d+z\s)/)
    for (let size = Math.ceil(parts.length / 2); size > 0; size = size === 1 ? 0 : Math.ceil(size / 2)) for (let i = 0; i < parts.length;) { const rest = parts.toSpliced(i, size); if (rest.length && await takes(kind, rest.join('')) >= 10_000) parts = rest; else i += size }
    console.log(`SMALLEST ${kind}, ${parts.join('').length} letters: ${short(parts.join(''))}`)
    return
  }
  console.log('SMALLEST: no text of it alone does')
}
async function tells() {
  if (process.env.HUNG) {
    // The same case alone, and after more and more others in the same Firefox.
    const hung = Number(process.env.HUNG)
    for (const before of [116]) {
      const other = await firefox(await rig('more'))
      Object.assign(tab, other.tab)
      await until('the agents are there', () => tab.inner(() => document.querySelectorAll('#agents button').length >= 3), 30_000)
      let seed = hung - before
      try {
        for (; seed <= hung; seed++) await oneCase(seed)
        console.log(`FREEZE: none, ${before} before it. ${JSON.stringify(other.busy().filter(({ memory }) => memory > 300))}`)
      } catch (error) {
        const from = other.busy()
        await sleep(5000)
        const now = other.busy().map(one => ({ ...one, now: +(one.worked - (from.find(({ pid }) => pid === one.pid)?.worked ?? 0)).toFixed(1) })).filter(({ now, memory }) => now > 1 || memory > 300)
        const lives = await Promise.race([tab.outer(() => 'answers').catch(error => error.message), sleep(5000).then(() => 'silent')])
        console.log(`SAYS ${JSON.stringify(await other.says()).slice(0, 6000)}`)
        console.log(`FREEZE: at ${seed}, ${seed - hung + before} after the start, ${error.message}. The tab ${lives}. In 5 s: ${JSON.stringify(now)}`)
      }
      other.kill()
      await sleep(2000)
    }
    return
  }
  const found = new Map()
  let [seed, slowest] = [Number(first), 0]
  for (; Date.now() < end; seed++) {
    let came
    const from = Date.now()
    try { came = await oneCase(seed) } catch (error) {
      console.log(`FOUND seed ${seed}: HANG: ${error.message}, ${at}`)
      await smallest(hung)
      throw new Error(`a text keeps it busy, after ${Date.now() - from} ms`)
    }
    slowest = Math.max(slowest, came.slowest)
    if (!came.wrong) continue
    const kind = came.wrong.replace(/"[^"]*"|\d+/g, '').slice(0, 60)
    found.set(kind, (found.get(kind) ?? 0) + 1)
    if (found.get(kind) > 1) continue
    let again = 0
    for (let i = 0; i < 3; i++) if ((await oneCase(seed)).wrong) again++
    console.log(`FOUND seed ${seed}: ${came.wrong}, again ${again} of 3\n    ${came.step}`)
  }
  console.log(`${seed - Number(first)} cases from seed ${first}, the slowest step took ${slowest} ms`)
  if (found.size) throw new Error(JSON.stringify([...found]))
}

// --- frame

/** Runs in the version that is in use. */
const hostile = seed => `
if (!location.search) {
  const of = (${dice})(${seed})
  const real = MessagePort.prototype.postMessage
  let port = null
  MessagePort.prototype.postMessage = function (...said) { port = this; return real.apply(this, said) }
  const KEYS = ['n', 'value', 'error', 'action', 'fault', 'ready', 't', 'target', 'text', 'id', 'queue', 'again', 'at', 'act', 'use', 'tried', 'all', 'digest', 'why', 'src', 'constructor', '__proto__', 'length']
  const WORDS = ['draft', 'prompt', 'show', 'stop', 'place', 'older', 'whole', 'companion', 'dismiss', 'use', '', 'k1', '__proto__', '<img src=x onerror=pwned=1>', 'x'.repeat(5000), '\\u0000']
  const some = deep => {
    switch (of(deep > 3 ? 8 : 12)) {
      case 0: return null
      case 1: return undefined
      case 2: return of(3) - 1
      case 3: return [NaN, Infinity, -0, 2 ** 53, ${process.env.WILD === '0' ? 9 : '10n'}][of(5)]
      case 4: case 5: return WORDS[of(WORDS.length)]
      case 6: return of(2) === 0
      case 7: return [new Date(NaN), new Map([[1, 2]]), new Uint8Array(9), /x/, new Error('e')][of(5)]
      case 8: return Array.from({ length: of(5) }, () => some(deep + 1))
      default: return thing(deep)
    }
  }
  const thing = deep => {
    const it = {}
    for (let left = of(5); left >= 0; left--) Object.defineProperty(it, KEYS[of(KEYS.length)], { value: some(deep + 1), enumerable: true, configurable: true })
    if (${process.env.WILD !== '0'} && of(50) === 0) it.self = it
    return it
  }
  const action = () => {
    const it = thing(2)
    if (of(3)) it.t = WORDS[of(10)]
    if (of(3)) it.target = target ?? 'k1'
    if (of(3)) it.text = 'said by a page ' + of(1e6)
    return it
  }
  setInterval(() => {
    for (let left = of(4); left >= 0 && port; left--) try {
      const said = of(3) ? { action: action() } : some(0)
      // These two end the page, as they should, so they are rare.
      if (said && of(150)) { delete said.fault; delete said.flood } else if (said) said.fault = WORDS[13]
      if (of(20)) real.call(port, said); else parent.postMessage(said, '*')
    } catch {}
  }, 40)
}
`
async function put(seed) {
  const dir = join(dirname(folder), 'new-page')
  const { readFile } = await import('node:fs/promises')
  const app = await readFile(new URL('ui/app.js', import.meta.url), 'utf8')
  await rm(dir, { recursive: true, force: true })
  await mkdir(dir)
  await writeFile(join(dir, 'app.js'), `${app}\n${hostile(seed)}`)
  await rm(folder, { recursive: true, force: true })
  await rename(dir, folder)
}
async function frame() {
  let [seed, most, rounds] = [Number(first), 0, 0]
  for (; Date.now() < end; seed++, rounds++) {
    await put(seed)
    await until('it is offered', async () => (await tab.bar()).includes('new version'), 30_000).catch(async error => { const { readFile } = await import('node:fs/promises'); throw new Error(`seed ${seed}: ${error.message}, the bar says ${await tab.bar()}, and Rig ${await readFile(join(dirname(folder), 'page-verdict.txt'), 'utf8')}`.replaceAll('\n', ' ')) })
    await tab.click('#bar button', tab.outer)
    // What is in use is the version that was put there, from its first moment on.
    const from = await until(`seed ${seed}: it is in use`, async () => { const now = await rig('inside'); return now.used && now }, 10_000)
    await sleep(1500)
    const stands = async () => {
      const now = Date.now()
      const wrong = await tab.outer(() => {
        const odd = [...document.body.querySelectorAll('*')].map(({ tagName }) => tagName).filter(name => !['DIV', 'BUTTON', 'IFRAME'].includes(name))
        if (odd.length) return `BREACH: the tab has ${odd}`
        if ('pwned' in window) return 'BREACH: words ran in the tab'
        if (document.querySelectorAll('iframe').length > 2) return 'GROWS: frames'
        return null
      })
      if (wrong) throw new Error(`seed ${seed}: ${wrong}`)
      if (Date.now() - now > 3000) throw new Error(`seed ${seed}: FAULT: the tab took ${Date.now() - now} ms to answer`)
      const inside = await rig('inside')
      if (inside.used !== from.used) throw new Error(`seed ${seed}: BREACH: the page changed by itself`)
      most = Math.max(most, inside.kept)
    }
    let ended = false
    for (const over = Date.now() + 45_000; Date.now() < over && !ended; await sleep(1500)) {
      await stands()
      const bar = await tab.bar()
      ended = bar.includes('failed') || bar.includes('closed')
    }
    await stands()
    // Then the person leaves it, and all is as it should be.
    // In the same tab, or by the command.
    if (rounds % 2 === 0 && !(await tab.bar()).includes('closed')) {
      await tab.click('#back', tab.outer)
      await until(`seed ${seed}: it asks which`, async () => (await tab.bar()).includes('the one before'))
      const from = await tab.outer(() => performance.timeOrigin)
      await tab.click('#bar button', tab.outer)
      await until(`seed ${seed}: STUCK: the tab goes back to the page before`, () => tab.outer(from => performance.timeOrigin !== from, from), 20_000)
    } else Object.assign(tab, await browser.open(pathToFileURL(await rig('built-in')).href))
    await until(`seed ${seed}: the agents are there`, () => tab.inner(() => document.querySelectorAll('#agents button').length >= 3), 20_000)
    await sleep(1000)
    await tab.click('#agents button:nth-child(1)')
    await sleep(600)
    await tab.click('textarea:not([hidden])')
    await browser.press('Control+A', 'Delete')
    const word = `by hand ${String(seed).replace(/\d/g, digit => 'bcdfghjkmn'[digit])}`
    await browser.type(word, 8)
    await browser.press('Enter')
    await until(`seed ${seed}: what the person says arrives once`, async () => Object.values((await rig('state')).said).flat().filter(text => text.includes(word)).length === 1, 20_000)
    const { memory } = await rig('inside')
    console.log(`seed ${seed}: Rig keeps ${most} bytes of it at most, ${memory} MB`)
  }
  console.log(`${rounds} rounds from seed ${first}`)
}

// --- slow

/** What agents and their tools do write, by the line. */
const ORDINARY = {
  prose: 'The owner answers what was granted, and nothing that came before it is lost. ',
  'prose in paragraphs': 'The owner answers what was granted, and nothing else.\n\n',
  'a list': '- one thing with `code` and **weight** and [a link](https://example.org/a)\n',
  'a numbered list': '12. one thing with `code` in it\n\n',
  code: '```rust\nlet cursor = session.read(after)?;\n```\n\n',
  'one fence of code': 'let cursor = session.read(after)?;\n',
  'JSON on one line': '{"id":12,"tags":["a","b"],"at":[1,[2,3]],"text":"x y"},',
  'an array on one line': '[1,2,3],[4,5,6],',
  'open brackets': 'matrix[i][j] = [[',
  'a table': '| name | 12.5 | ok |\n',
  'base64': 'iVBORw0KGgoAAAANSUhEUgAA',
  'a log': '2027-01-01T12:00:00Z INFO rig::node [worker-1] took `a` in 12ms\n',
  'a tree': '\u2502   \u251c\u2500\u2500 src/main.rs\n',
  'a progress bar': '\u2588',
  'a rule of dashes': '-', 'a rule of stars': '*', 'a rule of equals': '=', dots: '.',
  'escapes of a terminal': '\u001b[32mok\u001b[0m ',
  'CJK': '\u6f22\u5b57\u304b\u306a', Arabic: '\u0627\u0644\u0639\u0631\u0628\u064a\u0629 ', emoji: '\ud83e\udd8a',
  'family emoji': '\ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67',
  'a line of backticks': '`', 'unclosed code': '`x ', 'single fences': '``` ', 'empty lines': '\n',
  'a diff': '+    let x = a[i] * **b;\n-    let x = a[i];\n',
}
/** How long the page is at work on `text`, up to `most`, as a row of `kind`. */
async function takes(kind, text, most = 60_000) {
  const src = await tab.outer(async () => {
    const { open } = await import('/page.js')
    window.probe = await open(document.querySelector('iframe.shown').src)
    return probe.frame.src
  })
  const from = Date.now()
  const row = { id: 'r', kind, text, ...kind === 'tool' && { call: { tool: 'bash', arguments: '{}', status: 'done' } } }
  await tab.outer(row => { probe.tell([{ t: 'world', nodes: [], companion: null, agents: [] }, { t: 'chat', target: 'k1', draft: '', place: '', first: 0, rows: [row], pending: [] }]).catch(() => {}) }, row)
  for (;;) {
    // Once it answers a question that came after all that.
    const over = await tab.within(src, () => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(document.querySelector('.chat > *') !== null))))).catch(() => false)
    const ms = Date.now() - from
    if (over || ms > most) { await tab.outer(() => probe.close()).catch(() => {}); return ms }
    await sleep(20)
  }
}
async function slow() {
  const all = [...Object.entries(ORDINARY).map(([name, bit]) => [name, bit, true]), ...BITS.map(bit => [JSON.stringify(bit), bit, false])]
  // A row comes with up to 32 KB of text. All of it, once it is asked for, with up to 8 MB.
  for (const [name, bit, ordinary] of all) for (const kind of ordinary ? ['agent', 'tool'] : ['agent', 'user']) {
    if (Date.now() > end) return console.log('no time was left')
    const made = size => (name === 'one fence of code' ? '```rust\n' : '') + bit.repeat(Math.ceil(size / bit.length))
    const sizes = ordinary ? [32_000, 1_000_000] : [32_000]
    for (const size of sizes) {
      const ms = await takes(kind, made(size))
      const line = `${ms > 1000 ? 'SLOW' : 'fine'} ${ordinary ? 'ordinary' : 'odd'} ${kind} ${size} letters of ${name}: ${ms} ms`
      console.log(line)
      if (ms <= 1000) continue
      // The smallest size that takes a second.
      let [low, high] = [0, size]
      while (high - low > size / 64) { const middle = (low + high) / 2 | 0; if (await takes(kind, made(middle)) > 1000) high = middle; else low = middle }
      console.log(`     from ${high} letters on it takes more than a second`)
      break
    }
  }
}

try { await { tells, frame, slow }[mode]() } catch (error) { console.log(`SAYS ${JSON.stringify(await browser.says()).slice(0, 6000)}`); console.log(`WRONG ${error.message.split('\n')[0]}`) }
await browser.close()
console.log('OVER')
process.exit(0)
