// What must still work in a long chat of which only a part is laid out. Each
// returns what is wrong, or null, or that it cannot be asked of this engine.
import { sleep, within } from '../seam/play.js'
import { AGENTS, LONG, chatOf, mark } from './workload.js'

const world = { t: 'world', nodes: [], agents: AGENTS.map(({ target, node, name }) => ({ target, node, name, status: 'idle', busy: false })), companion: null }
const LAST = 499

/** Runs in the page: the rows one could see or scroll to. */
export const ROWS = `[...document.querySelectorAll('#log .user, #log .answer, #log .tool, #log .thought')].filter(row => !row.closest('[hidden]') && row.getClientRects().length)`
/** The first row in sight, as its number and its offset. */
export const topRow = view => view.evaluate(`(() => {
  const edge = document.getElementById('log').getBoundingClientRect().top
  const rows = ${ROWS}
  const at = rows.findIndex(row => row.getBoundingClientRect().bottom > edge)
  return { at, offset: rows[at].getBoundingClientRect().top - edge }
})()`)
export const samePlace = (a, b) => a.at === b.at && Math.abs(a.offset - b.offset) <= 4

const frames = (view, n = 4) => within(5000, view.evaluate(n => new Promise(done => { const next = () => n-- ? requestAnimationFrame(next) : done(); next() }), n), 'It draws no frames')
/** Scrolls by the wheel, as a person, and waits until it is over. */
export async function wheel(view, by) {
  await view.mouse.move(500, 300)
  if (Math.abs(by) < 1e6) await view.mouse.wheel(0, by)
  else await view.evaluate(by => { document.getElementById('log').scrollTop += by }, by) // farther than a wheel goes
  const at = () => view.evaluate(() => document.getElementById('log').scrollTop)
  // WebKit can take its time: over is when it stood still for a while.
  let last = await at()
  for (let still = 0, turns = 0; still < 6 && turns < 60; turns++) {
    await sleep(50)
    const now = await at()
    still = Math.abs(now - last) < 1 ? still + 1 : 0
    last = now
  }
}

/** What the old page lays out whole. If that fails too, the engine or the test is at fault. */
export const SHARED = ['finds a word far away', 'selects all of it', 'copies what is out of sight', 'is read aloud, far away too', 'jumps to an old message and stays there']

const checks = {
  async 'only a part is laid out'({ view }) {
    if (!await view.evaluate(() => CSS.supports('content-visibility', 'auto'))) return 'this engine cannot leave it out'
    const skipped = await view.evaluate(`!document.querySelector('#log .answer > *').checkVisibility({ contentVisibilityAuto: true })`)
    return skipped ? null : 'the first answer is laid out while the last is in sight'
  },
  async 'finds a word far away'({ view, count }) {
    const word = mark(LONG[500], 100)
    if (view.find) {
      await view.find(word) // as a person does, with the browser's own search
      return (await count(word)).seen ? null : 'its own search does not bring it into sight'
    }
    if (!await view.evaluate(() => 'find' in window)) return 'this engine has no search'
    if (!await view.evaluate(word => { document.activeElement.blur(); getSelection().removeAllRanges(); return window.find(word, true, false, true) }, word)) return 'it is not found'
    if (await view.evaluate(() => getSelection().toString()) !== word) return 'something else is found'
    // Chrome's search for scripts selects and does not scroll, in any page. Its own dialog does.
    await view.evaluate(() => getSelection().anchorNode.parentElement.scrollIntoView({ block: 'center' }))
    await frames(view, 10)
    return (await count(word)).seen ? null : 'it is found and cannot be brought into sight'
  },
  async 'selects all of it'({ view }) {
    await view.evaluate(`{ document.activeElement.blur(); const rows = ${ROWS}; getSelection().setBaseAndExtent(rows[0], 0, rows.at(-1), rows.at(-1).childNodes.length) }`)
    await frames(view, 10)
    const marks = Array.from({ length: LAST + 1 }, (_, i) => mark(LONG[500], i))
    const missing = await view.evaluate(marks => { const text = getSelection().toString(); return marks.filter(word => !text.includes(word)) }, marks)
    return missing.length ? `${missing.length} of ${LAST + 1} answers are not in it, ${missing[0]} first` : null
  },
  async 'copies what is out of sight'({ view, box }) {
    const marks = [3, 4, 5, 6, 7].map(step => mark(LONG[500], step))
    await view.evaluate(`{ document.activeElement.blur(); const rows = ${ROWS}
      const at = word => rows.find(row => row.textContent.includes(word))
      const last = at('${marks.at(-1)}')
      getSelection().setBaseAndExtent(at('${marks[0]}'), 0, last, last.childNodes.length) }`)
    await frames(view)
    await view.keyboard.press('Control+C')
    await view.evaluate(() => { getSelection().removeAllRanges(); document.querySelector('textarea').focus() })
    await view.keyboard.press('Control+V')
    await frames(view)
    const text = await box()
    await view.keyboard.press('Control+A')
    await view.keyboard.press('Delete')
    const missing = marks.filter(word => !text.includes(word))
    return missing.length ? `pasted ${text.length} letters without ${missing}` : null
  },
  /** In a Chrome that believes a screen reader runs: without one it leaves out what is skipped. */
  async 'is read aloud, far away too'({ view, context }, engine) {
    if (engine !== 'chrome') return 'not asked: this engine gives no accessibility tree here'
    const client = await context.newCDPSession(view)
    await client.send('Accessibility.enable')
    const { nodes } = await client.send('Accessibility.getFullAXTree')
    await client.detach()
    const all = nodes.filter(({ ignored }) => !ignored).map(({ name }) => name?.value ?? '').join('\n')
    const missing = [0, 100, LAST].map(step => mark(LONG[500], step)).filter(word => !all.includes(word))
    return missing.length ? `${missing} are not in the accessibility tree` : null
  },
  async 'jumps to an old message and stays there'({ view }) {
    const word = mark(LONG[500], 50)
    const offset = () => view.evaluate(`(() => { const row = ${ROWS}.find(row => row.textContent.includes('${word}')); return row.getBoundingClientRect().top - document.getElementById('log').getBoundingClientRect().top })()`)
    await view.evaluate(`${ROWS}.find(row => row.textContent.includes('${word}')).scrollIntoView({ block: 'start' })`)
    await sleep(500)
    const at = await offset()
    return Math.abs(at) <= 20 ? null : `it is ${Math.round(at)} px from the top`
  },
  async 'stays in place while a reply grows'({ view, tell }) {
    await wheel(view, -3000)
    const before = await topRow(view)
    for (let i = 0; i < 40; i++) await tell([{ t: 'live', fresh: i === 0, text: `more words ${i}\n\n` }])
    await frames(view)
    const after = await topRow(view)
    return samePlace(before, after) ? null : `from ${JSON.stringify(before)} to ${JSON.stringify(after)}`
  },
  async 'stays in place while older messages come above'({ view, tell, said, settle }) {
    // As if the 600 newest rows were all it was told, and then again 100 more each time.
    const agent = AGENTS.find(({ target }) => target === LONG[500])
    const all = chatOf(agent).map((item, i) => ({ ...item, id: `r${i}` }))
    let first = all.length - 600
    await tell([{ t: 'chat', target: agent.target, draft: '', place: '', first, items: all.slice(first), pending: [] }])
    const top = () => view.evaluate(`(() => {
      const edge = document.getElementById('log').getBoundingClientRect().top
      const row = ${ROWS}.find(row => row.getBoundingClientRect().bottom > edge)
      return { text: row.textContent.slice(0, 80), offset: row.getBoundingClientRect().top - edge }
    })()`)
    await view.evaluate(() => { document.getElementById('log').scrollTop = 300 })
    await sleep(500)
    for (let times = 0; times < 3; times++) {
      await settle()
      const asked = said.filter(({ t }) => t === 'older').length
      if (asked !== 1) return `near the top it asked ${asked} times for older messages`
      said.length = 0
      const before = await top()
      const more = all.slice(first - 100, first)
      first -= 100
      await tell([{ t: 'older', target: agent.target, first, items: more }])
      await frames(view, 10)
      const after = await top()
      if (before.text !== after.text || Math.abs(before.offset - after.offset) > 4) return `from ${JSON.stringify(before)} to ${JSON.stringify(after)}`
      await view.evaluate(() => { document.getElementById('log').scrollTop = 300 })
      await sleep(500)
    }
    return null
  },
  async 'follows the end, and not one who leaves it'({ view, tell, count }) {
    await wheel(view, 10_000_000)
    await wheel(view, 10_000_000) // heights that were a guess are known now
    await tell([{ t: 'live', fresh: true, text: 'one\n\n'.repeat(60) }])
    await tell([{ t: 'live', fresh: false, text: 'theend' }])
    await frames(view)
    if (!(await count('theend')).seen) return 'the end is not in sight'
    await wheel(view, -30) // less than a notch
    const before = await topRow(view)
    await tell([{ t: 'live', fresh: false, text: '\n\nmore'.repeat(20) }])
    await frames(view)
    const after = await topRow(view)
    return samePlace(before, after) ? null : `who leaves it is taken back: ${JSON.stringify(before)} to ${JSON.stringify(after)}`
  },
}

/** { name: what is wrong, or null }. Each has a page of its own, so none spoils another. */
export async function daily(engine, open, openHeard, files) {
  const agent = AGENTS.find(({ target }) => target === LONG[500])
  const chat = { t: 'chat', target: agent.target, draft: '', place: '', items: chatOf(agent), pending: [] }
  const results = {}
  for (const [name, check] of Object.entries(checks)) {
    let page
    try {
      page = await (name.startsWith('is read aloud') ? openHeard : open)(files)
      await page.tell([world, chat])
      await frames(page.view, 10)
      results[name] = await check(page, engine)
      page.fault()
    } catch (error) { results[name] = `it failed: ${error.message.split('\n')[0]}` } finally { await page?.close() }
  }
  return results
}
