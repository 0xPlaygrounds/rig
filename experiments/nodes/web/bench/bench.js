// node bench/bench.js chrome,servo
// Measures the page that was there before, the one in ui/ and a variant of it,
// in each engine, in random order, each session in a fresh browser. Times are the browser's own:
// from the event, as it stamped it, to the first task after the next frame was
// drawn. That leaves out the screen, and here there is no GPU. The page is told
// things directly: neither the trusted half nor a network is in these numbers.
import { appendFile, readFile, writeFile } from 'node:fs/promises'
import { engineOf } from '../drivers/engine.js'
import { memory } from './processes.js'
import { sleep, within } from '../seam/play.js'
import { ROWS, SHARED, daily, samePlace, topRow, wheel } from './daily.js'
import { AGENTS, KEYS, KEY_MS, LONG, NOTCH, NOTCHES, RETURNS, SESSIONS, STREAM_MS, TARGETS, WORLD_MS, chatOf, mark, random, reply } from './workload.js'

const ENGINES = (process.argv[2] ?? 'chrome').split(',')
const opens = Object.fromEntries(await Promise.all(ENGINES.map(async name => [name, { open: await engineOf(name), openHeard: await engineOf(name, ['--force-renderer-accessibility']) }])))
const NAMES = ['index.html', 'style.css', 'app.js', 'markdown.js']
const load = async dir => Object.fromEntries(await Promise.all(NAMES.map(async name => [name, await readFile(new URL(`${dir}/${name}`, import.meta.url), 'utf8')])))
const now = await load('../ui')
const PAGES = {
  before: await load('before'),
  now,
  /** As now, with only the last 60 rows there at all: what an engine gains that cannot skip, and what PR 3951 tried. */
  short: { ...now, 'style.css': `${now['style.css']}\n.chat > :nth-last-child(n + 62) { display: none; }\n` },
}
const TIMES = { before: 3, now: SESSIONS, short: 3 }
/** Every engine with every page, by a name for both. */
const RUNS = Object.fromEntries(ENGINES.flatMap(engine => Object.keys(PAGES).map(page => [`${engine} ${page}`, { engine, page }])))
const CHATS = new Map(AGENTS.map(agent => [agent.target, chatOf(agent)]))

/** Runs in the page. */
function meter() {
  const m = window.__meter = { on: false, moving: false, keys: [], ends: [], wheels: [], waiting: [], gaps: [], click: 0 }
  /** After the next frame was drawn. */
  m.after = done => requestAnimationFrame(() => {
    const { port1, port2 } = new MessageChannel()
    port1.onmessage = () => done(performance.now())
    port2.postMessage(0)
  })
  addEventListener('keydown', ({ timeStamp }) => { if (m.on) m.after(now => { m.keys.push(now - timeStamp); m.ends.push(Date.now()) }) }, true)
  addEventListener('wheel', ({ timeStamp }) => { if (m.on) m.waiting.push(timeStamp) }, { capture: true, passive: true })
  addEventListener('scroll', ({ target }) => {
    if (target.id !== 'log') return
    const due = m.waiting.splice(0)
    if (due.length) m.after(now => m.wheels.push(...due.map(stamp => now - stamp)))
  }, true)
  addEventListener('click', ({ timeStamp }) => { m.click = timeStamp }, true)
  let last = 0
  const frame = now => { if (m.moving && last) m.gaps.push(now - last); last = m.moving ? now : 0; requestAnimationFrame(frame) }
  requestAnimationFrame(frame)
}

async function session(engine, files, seed) {
  const r = random(seed)
  const began = performance.now()
  const page = await opens[engine].open(files)
  const { view } = page
  const samples = {}
  const wrong = []
  const kept = { drafts: [0, 0], places: [0, 0] }
  const lost = []
  let on = true
  const working = new Set(AGENTS.filter(({ busy }) => busy).map(({ target }) => target))
  try {
    await view.evaluate(meter)
    // --- the other side of the page
    const states = new Map(AGENTS.map(({ target }) => [target, { draft: '', place: '' }]))
    let shown = null
    let first = true
    let arrived = null
    const chat = target => ({ t: 'chat', target, ...states.get(target), items: CHATS.get(target), pending: [] })
    /** Tells the page and resolves once that is drawn: { page } is from there on, { all } from the click. */
    const timed = messages => within(10_000, view.evaluate(text => new Promise(done => {
      const from = performance.now()
      window.__take(text)
      window.__meter.after(now => done({ page: now - from, all: now - window.__meter.click }))
    }), JSON.stringify(messages)), 'The chat was never drawn')
    const turnTo = target => { shown = target; first = true; return timed([chat(target)]) }
    page.said.push = message => {
      if (message.t === 'draft') states.get(message.target).draft = message.text
      else if (message.t === 'place') states.get(message.target).place = message.at
      else if (message.t === 'show') turnTo(message.target).then(times => arrived?.resolve(times), error => arrived?.reject(error))
      return 0
    }
    let tick = 0
    const world = () => ({ t: 'world', nodes: [{ name: 'den', why: null }], companion: 'k1', agents: AGENTS.map(({ target, node, name }, i) => ({ target, node, name, busy: working.has(target), status: working.has(target) ? ['working', 'reads a file', 'runs a test'][(tick + i) % 3] : 'idle' })) })
    await page.tell([world()])
    await turnTo(LONG[1])
    samples['start to the first chat'] = [performance.now() - (page.began ?? began)]
    const small = memory()

    // --- what goes on meanwhile: a reply grows, and agents change what they do
    const pieces = reply(seed)
    const stream = (async () => {
      for (let i = 0; on; i = (i + 1) % pieces.length) {
        if (working.has(shown)) {
          const live = { t: 'live', fresh: first || i === 0, text: pieces[i] }
          first = false
          await page.tell([live])
        }
        await sleep(STREAM_MS)
      }
    })()
    // Not while a button is aimed at: the old page moves them as their words change.
    let [aiming, telling] = [false, null]
    const turning = (async () => { while (on) { if (!aiming) { tick++; telling = page.tell([world()]); await telling } await sleep(WORLD_MS) } })()
    const during = Promise.all([stream, turning])
    during.catch(() => {}) // looked at below
    const measured = async work => {
      await view.evaluate(() => Object.assign(window.__meter, { on: true, moving: true, keys: [], ends: [], wheels: [], waiting: [], gaps: [] }))
      await work()
      await view.evaluate(() => { window.__meter.moving = false })
      await sleep(200)
      return view.evaluate(() => { const { keys, ends, wheels, gaps, waiting } = Object.assign(window.__meter, { on: false }); return { keys, ends, wheels, gaps, unmoved: waiting.length } })
    }

    // --- typing and scrolling. All three are told as busy, whatever they are.
    for (const [steps, target] of Object.entries(LONG)) {
      const busy = working.has(target)
      working.add(target)
      await turnTo(target)
      // Both pages begin at the end and follow it: the old one keeps the height it had in the chat before.
      for (let i = 0; i < 3; i++) { await view.evaluate(() => { const log = document.getElementById('log'); log.scrollTop = log.scrollHeight }); await sleep(150) }
      await view.click('textarea')
      const letters = 'the quick brown fox naps by the warm fire now'.slice(0, KEYS)
      const sent = []
      const strike = view.keyboard.strike ?? (key => view.keyboard.press(key))
      const typed = await measured(async () => { for (const letter of letters) { sent.push(Date.now()); await strike(letter === ' ' ? 'Space' : letter); await sleep(KEY_MS) } })
      samples[`key, ${steps} steps`] = typed.keys
      // The same by the clock on the wall, from before the key was sent: no engine's own word for when it began.
      if (typed.ends.length === sent.length) samples[`key from outside, ${steps} steps`] = typed.ends.map((end, i) => end - sent[i])
      if (await page.box() !== letters) wrong.push(`typed ${letters}, found ${await page.box()}`)
      if (steps !== '1') {
        await view.mouse.move(500, 300)
        const scrolled = await measured(async () => { for (let i = 0; i < NOTCHES; i++) { await (view.mouse.spin ?? ((x, y) => view.mouse.wheel(x, y)))(0, i < NOTCHES * .7 ? -NOTCH : NOTCH); await sleep(16) } })
        samples[`wheel, ${steps} steps`] = scrolled.wheels
        if (scrolled.unmoved > NOTCHES / 10) wrong.push(`${scrolled.unmoved} notches moved nothing at ${steps} steps`)
        samples[`frame gap while scrolling, ${steps} steps`] = scrolled.gaps
      }
      if (!busy) working.delete(target)
    }

    // --- going from agent to agent
    const places = new Map()
    const visited = new Set(Object.values(LONG)) // drawn above
    const visits = { first: [], return: [], all: [] }
    const order = [...r.shuffle(AGENTS), ...Array.from({ length: RETURNS }, () => r.pick(AGENTS))]
    for (const [i, agent] of order.entries()) {
      const { target, steps } = agent
      if (target === shown) continue
      const known = visited.has(target)
      visited.add(target)
      arrived = Promise.withResolvers()
      aiming = true
      await telling
      await page.press([agent.node, agent.name])
      const times = await within(5000, arrived.promise, `${target} was never asked for`)
      arrived = null
      aiming = false
      visits[known ? 'return' : 'first'].push(times.page)
      visits.all.push(times.all)
      if (shown !== target) { wrong.push(`pressed ${target}, shown ${shown}`); continue }
      await sleep(150)
      if (!await view.evaluate(`${ROWS}.some(row => row.textContent.includes('${mark(target, steps - 1)}'))`)) wrong.push(`the end of ${target} is not there`)
      if (places.has(target)) {
        const { draft, place } = places.get(target)
        kept.drafts[1]++
        if (await page.box() === draft) kept.drafts[0]++
        if (place) { kept.places[1]++; const found = await topRow(view); if (samePlace(place, found)) kept.places[0]++; else lost.push({ target, steps, place, found }) }
      } else {
        // Something unsent in each, and another place in every second long one.
        const draft = `for ${target}`
        await view.click('textarea')
        await view.keyboard.press('Control+A')
        await view.keyboard.type(draft)
        const moves = steps > 1 && i % 2 === 0
        if (moves) await wheel(view, -700 - r.below(1500))
        places.set(target, { draft, place: moves ? await topRow(view) : null })
      }
    }
    samples['switch, first visit'] = visits.first
    samples['switch, return'] = visits.return
    samples['switch, from the click, with the test between'] = visits.all
    on = false
    await during
    page.fault()
    await sleep(1000)
    const taken = { blank: page.blank ?? { mib: 0, processes: 0, unread: 0 }, small, all: memory() }
    return { samples, kept, lost, wrong, taken, skips: await view.evaluate(() => CSS.supports('content-visibility', 'auto')) }
  } finally { on = false; await page.close(); await opens[engine].open.end?.() }
}

// --- numbers

const at = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.ceil(q * sorted.length) - 1)]
const sum = list => { const sorted = [...list].sort((a, b) => a - b); return { n: sorted.length, p50: at(sorted, .5), p95: at(sorted, .95), worst: sorted.at(-1) } }
const median = list => at([...list].sort((a, b) => a - b), .5)
const round = value => value === undefined ? '' : value < 100 ? value.toFixed(1) : String(Math.round(value))
/** The median of the sessions, and the lowest and highest of them. */
const spread = list => `${round(median(list))} (${round(Math.min(...list))}–${round(Math.max(...list))})`

const seed = Number(process.env.SEED ?? 1)
const r = random(seed)
const sessions = Object.fromEntries(Object.keys(RUNS).map(which => [which, []]))
const problems = []
for (let i = 0; i < SESSIONS; i++) {
  for (const which of r.shuffle(Object.keys(RUNS).filter(which => i < TIMES[RUNS[which].page]))) {
    try {
      const done = await session(RUNS[which].engine, PAGES[RUNS[which].page], seed * 100 + i)
      sessions[which].push({ ...done, sums: Object.fromEntries(Object.entries(done.samples).map(([name, list]) => [name, sum(list)])) })
      if (done.wrong.length) problems.push(...done.wrong.map(text => `${which}: ${text}`))
      console.log(`session ${i + 1}, ${which}: key at 500 ${round(sum(done.samples['key, 500 steps']).p95)} ms, drafts ${done.kept.drafts.join('/')}, places ${done.kept.places.join('/')}`)
    } catch (error) { problems.push(`${which}, session ${i + 1}: ${error.message.split('\n')[0]}`); console.log(problems.at(-1)) }
  }
}
const checks = {}
for (const [which, { engine, page }] of Object.entries(RUNS)) checks[which] = await daily(engine, opens[engine].open, opens[engine].openHeard, PAGES[page])

const metrics = [...new Set(Object.values(sessions).flat().flatMap(({ sums }) => Object.keys(sums)))]
const rows = metrics.flatMap(name => ['p50', 'p95', 'worst'].map(part => {
  const of = which => sessions[which].map(({ sums }) => sums[name]?.[part]).filter(value => value !== undefined)
  const all = Object.fromEntries(Object.keys(RUNS).map(which => [which, of(which)]))
  const target = TARGETS[name]?.[part]
  const counts = Object.values(sessions).flat().map(({ sums }) => sums[name]?.n ?? 0)
  if (part === 'p50' && Math.min(...counts) === 0) problems.push(`now or before: nothing was measured of ${name} in some session`)
  return { name, part, n: `${Math.min(...counts)}–${Math.max(...counts)}`, all, target, met: target === undefined ? {} : Object.fromEntries(Object.entries(all).filter(([, list]) => list.length).map(([which, list]) => [which, median(list) <= target])) }
}))
const total = (which, what) => sessions[which].reduce(([a, b], { kept }) => [a + kept[what][0], b + kept[what][1]], [0, 0]).join(' of ')
const took = (which, when) => { const all = sessions[which].map(({ taken }) => taken[when]); return all.length ? `${spread(all.map(({ mib }) => mib))} MiB in ${median(all.map(({ processes }) => processes))} processes${all.some(({ unread }) => unread) ? ', some not read' : ''}` : 'not known' }
await writeFile(`results-bench-${ENGINES.join('-')}.json`, JSON.stringify({ engines: ENGINES, seed, sessions, rows, checks, problems }, null, 1))

const text = [`## ${ENGINES.join(' and ')}: daily use, no GPU`, '',
  'Milliseconds. The median of the sessions (lowest–highest), and ✗ where that misses the target. Short is the new page with only the last 60 rows of a chat.', '',
  `| | | Each | ${Object.keys(RUNS).map(which => `${which}, ${sessions[which].length} sessions`).join(' | ')} | Target |`, `| --- | --- | --- | ${Object.keys(RUNS).map(() => '---').join(' | ')} | --- |`,
  ...rows.map(({ name, part, n, all, target, met }) => `| ${part === 'p50' ? name : ''} | ${part} | ${n ?? ''} | ${Object.entries(all).map(([which, list]) => list.length ? `${spread(list)}${met[which] === false ? ' ✗' : ''}` : '').join(' | ')} | ${target ?? ''} |`), '',
  ...Object.keys(RUNS).map(which => `- ${which}: unsent text kept ${total(which, 'drafts')}, place kept ${total(which, 'places')}; before it opens ${took(which, 'blank')}, after the first chat ${took(which, 'small')}, after all 20 ${took(which, 'all')}; can skip what is far away: ${sessions[which][0]?.skips}`), '',
  `| In a chat of 500 steps | ${Object.keys(RUNS).join(' | ')} |`, `| --- | ${Object.keys(RUNS).map(() => '---').join(' | ')} |`,
  ...Object.keys(Object.values(checks)[0]).map(name => `| ${name} | ${Object.values(checks).map(check => check[name] ?? 'yes').join(' | ')} |`), '',
  ...problems.length ? ['Problems:', '', ...problems.map(text => `- ${text}`), ''] : []].join('\n')
console.log(text)
if (process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY, text)

// Speed is reported, and so is an engine on trial. What worked in Chrome must go on working.
const ours = `${ENGINES[0]} now`
const broken = Object.entries(checks[ours]).some(([name, why]) => why !== null && !why.startsWith('not asked') && !(SHARED.includes(name) && checks[`${ENGINES[0]} before`][name] !== null))
const lost = sessions[ours].length < SESSIONS || sessions[ours].some(({ kept }) => Object.values(kept).some(([a, b]) => a !== b || b === 0))
process.exit(broken || lost || problems.some(text => text.startsWith(ours)) ? 1 : 0)
