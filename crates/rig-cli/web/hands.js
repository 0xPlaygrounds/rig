// node hands.js <file> <folder of the page>
// The tab in the Firefox that is installed, over a real session, used as a
// person does: with real keys and clicks, and each page in a process of its own.
// It asks the test around it for what only Rig can do: a line with a word on
// stdout, and a line of JSON on stdin once it is done.
import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { createInterface } from 'node:readline'
import { createServer } from 'node:http'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { firefox } from './drivers/firefox.js'
import { sleep } from './seam/play.js'
import { broken, good } from './traces/edits.js'
import { traces } from './traces/traces.js'

const [file, folder] = process.argv.slice(2)
const lines = createInterface({ input: process.stdin })[Symbol.asyncIterator]()
/** `more`: another file that opens a tab. `built-in`: the same, with the page that is built in. `down`, `up`: Rig ends and comes back. `long`, `longer`: a conversation of 500 answers, or of 1500. */
const rig = async word => { console.log(word); return JSON.parse((await lines.next()).value) }
const shipped = Object.fromEntries(await Promise.all((await readdir(new URL('ui/', import.meta.url))).map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))

const until = async (what, holds, ms = 20_000) => {
  let last
  for (const end = Date.now() + ms; ; await sleep(50)) {
    try { last = await holds(); if (last) return last } catch (error) { last = error.message }
    if (Date.now() > end) throw new Error(`${what} (${ms} ms, at last ${JSON.stringify(last)})`)
  }
}
const is = (what, one, other) => { if (one !== other) throw new Error(`${what}: ${JSON.stringify(one)}, not ${JSON.stringify(other)}`) }

// --- versions of the page

let edits = 0
async function control(name) {
  const read = name => {
    const node = document.querySelector(`[role="dialog"][aria-label="${name}"], form[aria-label="${name}"]`)
    return node && { open: !node.hidden, text: node.innerText }
  }
  return await tab.outer(read, name) ?? await tab.inner(read, name)
}

/** Puts a version into the folder in one step, so that none is tried half written. Each is another one. */
async function put(files) {
  const given = { ...files, 'style.css': `${files['style.css']}\n/* ${++edits} */\n` }
  const dir = join(dirname(folder), 'new-page')
  await rm(dir, { recursive: true, force: true })
  await mkdir(dir)
  for (const [name, text] of Object.entries(given)) if (text !== shipped[name]) await writeFile(`${dir}/${name}`, text)
  await rm(folder, { recursive: true, force: true })
  await rename(dir, folder)
}
const color = text => files => ({ ...files, 'style.css': `${files['style.css']}\nbody { background: ${text}; }\n` })
const more = text => files => ({ ...files, 'app.js': `${files['app.js']}\n${text}\n` })
const said = () => readFile(join(dirname(folder), 'page-verdict.txt'), 'utf8').catch(() => '')
/** Puts `files` there, and resolves to what Rig says once it was tried. */
async function tried(files) {
  const before = (await said()).split('\n')[0]
  await put(files)
  return until('no verdict', async () => { const [digest, why] = (await said()).split('\n'); return digest !== before && !why.startsWith('Not checked yet') && why })
}

const browser = await firefox(file)
const { tab } = browser
const press = browser.press
const offered = () => until('a new version is offered', async () => (await tab.bar()).includes('new version'))
const shown = () => tab.inner(() => getComputedStyle(document.body).backgroundColor)
const into = async () => { await tab.click('textarea:not([hidden])'); await until('the cursor is in the box', () => tab.inner(() => document.activeElement?.localName === 'textarea')) }
/** Presses again if it has to: Firefox drops what is pressed in the first moment of a page. */
const empty = () => until('the box is empty', async () => {
  if (await tab.box() === '') return true
  await into()
  await press('Control+A', 'Delete')
  await sleep(200)
  return await tab.box() === ''
})
const types = async text => { const before = await tab.box(); await browser.type(text); await until(`${text} is typed`, async () => await tab.box() === before + text) }
/** Presses the button that is offered, and waits for the page that has `background`, and then as long as a hand takes. Firefox drops what is pressed in the first moment of a page. */
async function change(background, rest = 500) {
  await tab.click('#bar button', tab.outer)
  await until(`the page is ${background}`, async () => await shown() === background)
  await sleep(rest)
}
/** The first row in sight, and how far its top is from the top. */
const topRow = () => tab.inner(() => {
  const edge = document.getElementById('log').getBoundingClientRect().top
  const row = [...document.querySelectorAll('.chat:not([hidden]) > *')].find(row => row.getBoundingClientRect().bottom > edge)
  return { id: row.dataset.id, text: row.textContent.slice(0, 60), offset: Math.round(row.getBoundingClientRect().top - edge) }
})
/** The same row is where it was. Which one is the first in sight can change by a part of a pixel. */
const samePlace = async (what, one) => {
  const now = await tab.inner(id => {
    const row = [...document.querySelectorAll('.chat:not([hidden]) > *')].find(row => row.dataset.id === id)
    return row && Math.round(row.getBoundingClientRect().top - document.getElementById('log').getBoundingClientRect().top)
  }, one.id)
  if (typeof now !== 'number' || Math.abs(one.offset - now) > 4) throw new Error(`${what}: ${JSON.stringify(one)} is now at ${now}, and first is ${JSON.stringify(await topRow())}`)
}
/** Whether a word is in sight. */
const sees = word => tab.inner(word => {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  while (walker.nextNode()) {
    const at = walker.currentNode.data.indexOf(word)
    if (at < 0) continue
    const range = document.createRange()
    range.setStart(walker.currentNode, at)
    range.setEnd(walker.currentNode, at + word.length)
    const { x, y, width, height } = range.getBoundingClientRect()
    if (width && walker.currentNode.parentElement.contains(document.elementFromPoint(x + width / 2, y + height / 2))) return true
  }
  return false
}, word)

const failed = []
/** One that fails says so, and the others go on. */
async function check(name, work) {
  const from = Date.now()
  let why = null
  try { await work() } catch (error) { why = error.message.split('\n')[0]; failed.push(name) }
  console.log(`${why ? 'WRONG' : 'ok   '} ${name}${why ? `: ${why}` : ''} (${Date.now() - from} ms)`)
}

await check('the tab opens from its file and a message is answered once', async () => {
  await until('the agent is there', () => tab.inner(() => document.querySelectorAll('#agents button').length > 0), 40_000)
  is('the address', await tab.outer(() => location.hash), '')
  await tab.click('#agents button')
  await into()
  await types('go')
  await press('Enter')
  await until('it is answered', () => tab.inner(() => document.getElementById('log').innerText.includes('finished')))
  is('messages', await tab.inner(() => document.querySelectorAll('.chat:not([hidden]) .user').length), 1)
})

await check('the page that is shipped passes every trace', async () => {
  const why = await tab.outer(async traces => {
    const [{ open }, { rehearse }] = await Promise.all([import('/page.js'), import('/play.js')])
    const { src } = document.querySelector('iframe.shown')
    return rehearse(() => open(src), traces, 7)
  }, traces)
  if (why !== null) throw new Error(why)
})

await check('the tab connects again when Rig does not take what it says', async () => {
  await empty()
  await tab.outer(() => {
    const real = fetch
    window.told = { news: 0, said: 0, cut: 1 }
    window.fetch = async (path, ...rest) => {
      if (path === 'did' && told.cut-- > 0) throw new TypeError('cut')
      const answer = await real(path, ...rest)
      if (path === 'news') told.news++
      if (path === 'did' && answer.ok) told.said++
      return answer
    }
  })
  await types('cut off')
  await until('it listens again', () => tab.outer(() => told.news === 1))
  const before = await tab.outer(() => told.said)
  await types(' and on')
  await until('it is heard', async () => await tab.outer(() => told.said) > before)
  is('the bar', await tab.bar(), '')
})

/** What the short trial in the tab lets through: a long chat is no part of it. */
const LET_THROUGH = ['stays at the top']
for (const [name, edit] of Object.entries(broken)) await check(`${LET_THROUGH.includes(name) ? 'known to pass' : 'refused'}: ${name}`, async () => {
  await empty()
  const verdict = tried(edit(shipped))
  verdict.catch(() => {})
  // The page in use goes on meanwhile, also beside one that never ends.
  await types('going on')
  const why = await verdict
  if (why.startsWith('It works') !== LET_THROUGH.includes(name)) throw new Error(`Rig says: ${why}`)
  if (!LET_THROUGH.includes(name)) is('the bar', await tab.bar(), '')
})

await check('typing goes on while a version is tried', async () => {
  await empty()
  const verdict = tried(good['other colors'](shipped))
  verdict.catch(() => {})
  const text = 'abcdefghij'.repeat(6)
  await browser.type(text, 40)
  is('the verdict', await verdict, 'It works, and waits for a click.')
  is('the box', await tab.box(), text)
})
for (const [name, edit] of Object.entries(good).filter(([name]) => name !== 'other colors')) await check(`offered: ${name}`, async () => {
  is('the verdict', await tried(edit(shipped)), 'It works, and waits for a click.')
  await offered()
})

for (let i = 1; i <= 10; i++) await check(`change ${i} of 10: text, cursor and keys`, async () => {
  const [now, next] = [await shown(), `rgb(${i}, 30, 40)`]
  await empty()
  await types('hello')
  await press('ArrowLeft', 'ArrowLeft')
  await tried(color(next)(shipped))
  await offered()
  await sleep(300)
  is('the page before the click', await shown(), now)
  await change(next, 0)
  is('the text', await until('the text is there', () => tab.box()), 'hello')
  // Which of these gets in says for how long Firefox drops keys. None may be lost after that.
  const [keys, at, from] = ['abcdefghijkmnpqrstuv', [], Date.now()]
  for (const key of keys) { at.push(Date.now() - from); await browser.type(key) }
  const typed = await until('the keys go where the cursor was', async () => { const typed = /^hel(.+)lo$/.exec(await tab.box())?.[1]; return typed?.endsWith(keys.at(-1)) && typed }, 5000)
  if (!keys.endsWith(typed)) throw new Error(`keys were lost in between: ${typed}`)
  const after = at[keys.length - typed.length]
  console.log(`      the keys get in ${after} ms after the text is there`)
  if (after > 500) throw new Error(`that is ${after} ms`)
})

await check('1: a broken edit and F5 leave the page that is in use', async () => {
  const now = await shown()
  await empty()
  await types('kept')
  const why = await tried(broken['throws at start'](shipped))
  if (why.startsWith('It works')) throw new Error('it passed')
  await press('F5')
  await sleep(500)
  await until('the same page is back', async () => await shown() === now)
  is('the text', await until('the text is there', () => tab.box()), 'kept')
})
await check('1: a page that fails later gives way to the one before it', async () => {
  const now = await shown()
  await tried(more("if (!location.search) setTimeout(() => null.x, 1500)")(color('rgb(90, 0, 0)')(shipped)))
  await offered()
  await change('rgb(90, 0, 0)')
  await until('it is said to have failed', async () => (await tab.bar()).includes('failed'))
  await change(now)
})

await check('the corner leads back from a page that leaves nothing to click on', async () => {
  const now = await shown()
  await empty()
  await types('still here')
  // It passes, and then covers all of itself and takes every key and click.
  await tried(more("if (!location.search) { for (const kind of ['keydown', 'mousedown', 'click']) addEventListener(kind, event => { event.preventDefault(); event.stopImmediatePropagation() }, true); document.body.append(Object.assign(document.createElement('div'), { style: 'position: fixed; inset: 0; z-index: 2147483647; background: #600' })) }")(color('rgb(80, 0, 0)')(shipped)))
  await offered()
  await change('rgb(80, 0, 0)')
  await press('Control+B')
  await press('b')
  await until('it asks which', async () => (await tab.bar()).includes('the one before'))
  await change(now)
  is('the text', await until('the text is there', () => tab.box()), 'still here')
  await sleep(4000)
  is('the bar, as it is not offered again', await tab.bar(), '')
})
await check('keys and the outer strip still work when the page replaces port methods', async () => {
  const now = await shown()
  const edit = `if (!location.search) {
    MessagePort.prototype.postMessage = () => {}
    addEventListener('keydown', event => event.stopImmediatePropagation(), true)
  }`
  await tried(more(edit)(color('rgb(40, 10, 30)')(shipped)))
  await offered()
  await change('rgb(40, 10, 30)')
  await press('Control+B')
  await press('b')
  await until('the keys offer a way back', async () => (await tab.bar()).includes('the one before'))
  await tab.click('#bar button:last-child', tab.outer)
  await until('the menu closes', async () => await tab.bar() === '')
  is('the page stays', await shown(), 'rgb(40, 10, 30)')
  await tab.click('#back', tab.outer)
  await until('the strip offers a way back', async () => (await tab.bar()).includes('the one before'))
  await change(now)
})
await check('the corner leads back from a page that breaks each message to Rig', async () => {
  const now = await shown()
  await tried(more(`if (!location.search) {
    const real = MessagePort.prototype.postMessage
    MessagePort.prototype.postMessage = function (...said) { MessagePort.prototype.postMessage = real; setInterval(() => real.call(this, { action: { t: 'draft', target: 'k', text: 1n } }), 50); return real.apply(this, said) }
  }`)(color('rgb(0, 80, 80)')(shipped)))
  await offered()
  await change('rgb(0, 80, 80)')
  await sleep(1500)
  await press('Control+B')
  await press('b')
  await until('it asks which', async () => (await tab.bar()).includes('the one before'))
  await change(now)
})
await check('the command leads back to the page that is built in', async () => {
  const before = await shown()
  const next = await browser.open(pathToFileURL(await rig('built-in')).href)
  await until('the page that is built in is there', async () => await next.inner(() => getComputedStyle(document.body).backgroundColor) === 'rgb(0, 0, 0)')
  // And the one before is still there to go back to.
  await press('Control+B')
  await press('b')
  await until('it asks which', async () => (await next.bar()).includes('the one before'))
  await next.click('#bar button', next.outer)
  await until('it is back', async () => await next.inner(() => getComputedStyle(document.body).backgroundColor) === before)
  await sleep(4000)
  is('the bar, as the bad one is not offered again', await next.bar(), '')
  Object.assign(tab, next)
})

await check('2: an edit made while the tab is hidden waits, and is then offered', async () => {
  const other = await browser.open('about:blank')
  await until('the tab is hidden', () => tab.outer(() => document.visibilityState === 'hidden'))
  const before = (await said()).split('\n')[0]
  await put(color('rgb(0, 60, 0)')(shipped))
  await until('Rig knows of it', async () => (await said()).split('\n')[0] !== before)
  await sleep(6000) // longer than any part of a trial may take
  const [, why] = (await said()).split('\n')
  if (!why.startsWith('Not checked yet')) throw new Error(`it says: ${why}`)
  await tab.front()
  await offered()
  await change('rgb(0, 60, 0)')
  void other
})
await check('2: one that is hidden in the middle of its trial is tried again', async () => {
  await put(color('rgb(0, 70, 0)')(shipped))
  await until('it is on trial', () => tab.outer(() => document.querySelector('iframe:not(.shown)') !== null), 10_000)
  await browser.open('about:blank')
  await sleep(5000)
  await tab.front()
  await offered()
  await change('rgb(0, 70, 0)')
})

await check('a part in a file of its own has a command, a key and the rows', async () => {
  const part = `export const parts = [page => ({ commands: [{ key: 'g', name: 'say hello', group: 'Mine', does: () => page.write('hello ') }], key: event => event.key === 'F4' && (page.write('four'), true), row(told, node) { node.dataset.mine = told.kind } })]`
  const before = await shown()
  await put(color('rgb(0, 50, 90)')({ ...shipped, 'parts.js': part }))
  await offered()
  await change('rgb(0, 50, 90)')
  await empty()
  await press('Control+B')
  await until('the list has it', async () => (await control('Commands')).text.includes('say hello'))
  await press('g')
  await until('the command was done', async () => await tab.box() === 'hello ')
  await press('F4')
  await until('the key was taken', async () => await tab.box() === 'hello four')
  is('a row was given to it', await tab.inner(() => document.querySelectorAll('[data-mine]').length > 0), true)
  await empty()
  await put(color(before)(shipped))
  await offered()
  await change(before)
})
await check('the list of commands keeps the keys though the page takes them', async () => {
  await press('Control+B')
  await until('the list is open', async () => (await control('Commands')).open)
  await tab.inner(() => document.querySelector('textarea:not([hidden])').focus())
  await press('n')
  await until('the form is open', async () => (await control('New session')).open, 3000)
  await press('Escape')
  await until('the page has the keys again', () => tab.outer(() => document.activeElement.localName === 'iframe'), 3000)
  await types('mine')
  await empty()
})
await check('a button stays with its agent when the list changes', async () => {
  const src = await tab.outer(async () => {
    const { open } = await import('/page.js')
    window.probe = await open(document.querySelector('iframe.shown').src)
    return probe.frame.src
  })
  const list = names => tab.outer(names => probe.tell([{ t: 'world', nodes: [], companion: null, agents: names.map(name => ({ target: name, node: 'n', name, status: 'idle', state: 'Idle', busy: false, turn: null })) }]), names)
  await list(['anna', 'bruno'])
  await tab.within(src, () => { window.held = document.querySelectorAll('#agents button')[1] })
  await list(['carla', 'anna', 'bruno'])
  const now = await tab.within(src, () => [held.textContent, held.isConnected, document.querySelectorAll('#agents button').length])
  await tab.outer(() => probe.close())
  is('the button', now[0].includes('bruno') && now[1], true)
  is('buttons', now[2], 3)
})
/** Puts `text` into the box as if it were pasted, and presses Enter. */
async function pastes(text) {
  await empty()
  await tab.inner(text => { const box = document.querySelector('textarea:not([hidden])'); box.value = text; box.dispatchEvent(new InputEvent('input', { bubbles: true })) }, text)
  await press('Enter')
  await until('the box is empty', async () => await tab.box() === '')
}
const mine = word => tab.inner(word => [...document.querySelectorAll('.chat:not([hidden]) .user')].filter(row => row.innerText.includes(word)).length, word)
await check('a message with half of a letter holds up none after it', async () => {
  await pastes('broken \ud83e letter')
  await pastes('goes after the broken one')
  await until('the next one is there', async () => await mine('goes after the broken one') === 1)
})
await check('a message that is too long stays until it is dismissed', async () => {
  const waits = () => tab.inner(() => document.getElementById('pending').innerText.includes('much too long'))
  await pastes(`much too long ${'x'.repeat(310_000)}`)
  await until('it is in sight', waits)
  await pastes('goes after the long one')
  await until('the next one is there', async () => await mine('goes after the long one') === 1)
  is('it is in sight', await waits(), true)
  await press('F5')
  await sleep(700)
  await until('it is in sight after F5', waits)
  await tab.inner(() => [...document.querySelectorAll('#pending > *')].find(row => row.innerText.includes('much too long')).querySelector('button').click())
  await until('it is gone', async () => !await waits())
})
await check('what is typed right before F5 is there after it', async () => {
  for (const word of ['one', 'two', 'three', 'four', 'five']) {
    await empty()
    await types(`right before ${word}`)
    await press('F5')
    await sleep(700)
    is('the box', await until('the page is there', () => tab.box().then(text => text || (sleep(1500).then(() => tab.box())))), `right before ${word}`)
  }
})
await check('all that is typed while Rig comes back is there', async () => {
  await empty()
  const text = 'abcdefghij'.repeat(12)
  await types('before ')
  await rig('down')
  const typing = browser.type(text, 25)
  await sleep(800)
  await rig('up')
  await typing
  await sleep(1500)
  is('the box', await tab.box(), `before ${text}`)
})
await check('with no room left an older draft does not come back', async () => {
  await empty()
  await types('older')
  await tab.outer(() => { let all = ''; for (let size = 1 << 20; size > 0;) try { localStorage.setItem('filler', all + 'x'.repeat(size)); all += 'x'.repeat(size) } catch { size >>= 1 } })
  await types(' and newer')
  await sleep(1500)
  await press('F5')
  await sleep(700)
  is('the box', await until('the text is there', () => tab.box()), 'older and newer')
  await tab.outer(() => localStorage.removeItem('filler'))
})

await check('3: what was offered is offered again after a restart, and typing goes on', async () => {
  await empty()
  await types('before ')
  await tried(color('rgb(0, 0, 80)')(shipped))
  await offered()
  await rig('down')
  await until('the tab says so', async () => (await tab.bar()).includes('restarting'))
  await types('and while it was away')
  await rig('up')
  await offered()
  is('the text', await tab.box(), 'before and while it was away')
  await change('rgb(0, 0, 80)')
  is('the text after it', await until('the text is there', () => tab.box()), 'before and while it was away')
})

await check('4: a message goes out when the browser has no room left', async () => {
  await empty()
  const left = await tab.outer(() => {
    let text = 'x'.repeat(1 << 20)
    let all = ''
    while (text) try { localStorage.setItem('filler', all + text); all += text } catch { text = text.slice(text.length / 2 | 0); if (text.length < 2) text = '' }
    try { localStorage.setItem('one', 'more than there is room for'); localStorage.removeItem('one'); return 'room' } catch { return 'none' }
  })
  is('room', left, 'none')
  await types('is this lost')
  await press('Enter')
  await until('it is there', async () => await mine('is this lost') > 0)
  await sleep(2000)
  is('how often it is there', await mine('is this lost'), 1)
  await tab.outer(() => localStorage.removeItem('filler'))
})

const FLOOD = 'setInterval(() => { for (let i = 0; i < 3000; i++) rig.send({ t: "draft", target: "none", text: "y" }) })'
await check('6: a version that floods the tab on trial is refused', async () => {
  await empty()
  const verdict = tried(more(FLOOD)(shipped))
  verdict.catch(() => {})
  await types('going on')
  const why = await verdict
  console.log(`      Rig says: ${why}`)
  if (why.startsWith('It works')) throw new Error('it passed')
})
await check('6: one that floods in use is taken out by itself', async () => {
  const now = await shown()
  await tried(more(`if (!location.search) setTimeout(() => { ${FLOOD} }, 1500)`)(color('rgb(90, 0, 90)')(shipped)))
  await offered()
  await change('rgb(90, 0, 90)')
  await until('the one before is back', async () => await shown() === now).catch(async error => { throw new Error(`${error.message}, with ${await shown().catch(error => error.message)} and the bar: ${await tab.bar()}`) })
})

await check('7: nothing is said to have failed after a sleep', async () => {
  await empty()
  for (let i = 0; i < 3; i++) {
    await browser.asleep(5000)
    for (const end = Date.now() + 5000; Date.now() < end; await sleep(100)) { const bar = await tab.bar(); if (bar.includes('failed')) throw new Error(bar) }
  }
  await types('awake')
})

await check('another page of the same browser reaches nothing', async () => {
  const evil = createServer((_, response) => { response.writeHead(200, { 'content-type': 'text/html' }); response.end('<p>evil') })
  await new Promise(resolve => evil.listen(0, '127.0.0.1', resolve))
  const stranger = await browser.open(`http://evil.localhost:${evil.address().port}/`)
  await until('it is there', () => stranger.outer(() => document.body.innerText === 'evil'))
  const reached = await stranger.outer(async origin => {
    const reads = async (path, options) => { try { return (await fetch(`${origin}${path}`, options)).ok } catch { return false } }
    return [await reads('/'), await reads('/news'), await reads('/hello', { method: 'POST', body: JSON.stringify({ word: 'x'.repeat(64) }) }), await reads('/say', { method: 'POST', body: '[]' })]
  }, await tab.outer(() => location.origin))
  evil.close()
  evil.closeAllConnections()
  await tab.front()
  is('what it reached', reached.join(), 'false,false,false,false')
})

await rig('long')
await check('a long chat begins at its end', () => until('the last answer is at the lower edge', () => tab.inner(() => {
  const [log, last] = [document.getElementById('log'), document.querySelector('.chat:not([hidden])').lastElementChild]
  const [edge, { top, bottom }] = [log.getBoundingClientRect(), last.getBoundingClientRect()]
  return last.textContent.includes('mark499e') && top < edge.bottom && bottom <= edge.bottom + 1 && bottom > edge.bottom - 60
})))
await check('two long answers are shown whole, both asked for at once', async () => {
  const buttons = () => tab.inner(() => document.querySelectorAll('.whole').length)
  await until('both are there', async () => await buttons() === 2)
  await tab.inner(() => document.querySelectorAll('.whole').forEach(button => button.click()))
  await until('both came', async () => await buttons() === 0)
})
await check('a long text with a word from right to left is drawn at once, and copied as it is', async () => {
  const src = await tab.outer(async () => { const { open } = await import('/page.js'); window.probe = await open(document.querySelector('iframe.shown').src); return probe.frame.src })
  const lines = Array.from({ length: 30_000 }, (_, i) => i === 7 ? 'INFO \u05e9\u05dc\u05d5\u05dd' : `INFO line ${i}`).join('\n')
  for (const [kind, text] of [['agent', `\`\`\`\n${lines}\n\`\`\``], ['tool', lines], ['user', lines], ['notice', lines]]) {
    const from = Date.now()
    await tab.outer((kind, text) => probe.tell([{ t: 'chat', target: 'k1', place: '', first: 0, pending: [], rows: [{ id: kind, kind, text, ...kind === 'tool' && { call: { tool: 'bash', arguments: '{}', status: 'done' } } }] }]), kind, text)
    await tab.outer(() => probe.ask('drawn'))
    const ms = Date.now() - from
    console.log(`      ${kind}: ${ms} ms`)
    if (ms > 2000) throw new Error(`${kind} takes ${ms} ms`)
    const copied = await tab.within(src, () => { const row = document.querySelector('.chat:not([hidden]) > *'); (row.querySelector('code') ?? row.querySelector('.output') ?? row).style.maxHeight = 'none'; getSelection().selectAllChildren(row.querySelector('code') ?? row.querySelector('.output') ?? row); return getSelection().toString() })
    is(`what is copied of ${kind}`, copied.trim() === lines, true)
  }
  await tab.outer(() => probe.close())
})
await check('the search of the browser finds what is far away', async () => {
  await press('Control+F')
  await sleep(500)
  await browser.type('mark300e')
  await sleep(700)
  await press('Enter')
  await until('it is in sight', () => sees('mark300e'), 5000)
  await press('Escape')
})
await check('what is out of sight is selected and copied', async () => {
  await empty()
  const words = ['mark310e', 'mark311e', 'mark312e']
  await tab.inner(words => {
    document.activeElement.blur()
    const at = word => [...document.querySelectorAll('.chat:not([hidden]) > *')].find(row => row.textContent.includes(word))
    const last = at(words.at(-1))
    getSelection().setBaseAndExtent(at(words[0]), 0, last, last.childNodes.length)
  }, words)
  await sleep(300)
  await press('Control+C')
  await sleep(300)
  await into()
  await press('Control+V')
  await until('all of it is pasted', async () => { const box = await tab.box(); return words.every(word => box.includes(word)) })
  await empty()
})
await check('an old answer one jumps to stays in sight', async () => {
  await tab.inner(() => [...document.querySelectorAll('.chat:not([hidden]) > *')].find(row => row.textContent.includes('mark250e')).scrollIntoView())
  await sleep(700)
  if (!await sees('mark250e')) throw new Error('it is not in sight')
})
await check('the place is there after a change', async () => {
  await tab.inner(() => [...document.querySelectorAll('.chat:not([hidden]) > *')].find(row => row.textContent.includes('mark400e')).scrollIntoView())
  await sleep(500)
  await browser.wheel(-2)
  await tried(color('rgb(20, 20, 60)')(shipped))
  await offered()
  const top = await topRow()
  await change('rgb(20, 20, 60)')
  await sleep(1500)
  await samePlace('the place', top)
})
await check('older messages come above, and the place stays', async () => {
  // One fetch brings some 300 answers, so this takes more than the 500 of before.
  await rig('longer')
  await until('the longer one is there', () => tab.inner(() => document.getElementById('log').textContent.includes('mark1499e')))
  for (let i = 0; i < 2; i++) {
    const rows = () => tab.inner(() => document.querySelectorAll('.chat:not([hidden]) > *').length)
    const before = await rows()
    await tab.inner(() => { document.getElementById('log').scrollTop = 300 })
    const top = await topRow()
    const now = await until('there are more rows', async () => { const now = await rows(); return now > before && now }, 10_000).catch(async error => { throw new Error(`${error.message}, and the button says: ${await tab.inner(() => document.getElementById('older').hidden ? 'nothing' : document.getElementById('older').textContent)}`) })
    await sleep(300)
    await samePlace('the place', top)
  }
})

await check('5: an older tab neither sends nor keeps anything any more', async () => {
  await empty()
  const second = await browser.open(pathToFileURL(await rig('more')).href)
  await until('the newer tab has the agent', () => second.inner(() => document.querySelectorAll('#agents button').length > 0))
  await until('the older one says so', async () => (await tab.bar()).includes('newer tab'))
  await second.click('textarea:not([hidden])')
  await browser.type('newer')
  await until('it is typed', async () => await second.box() === 'newer')
  await tab.front()
  is('pages in the older tab', await tab.outer(() => document.querySelectorAll('iframe').length), 0)
  await browser.type('from the one before')
  await press('Enter')
  await second.front()
  await press('F5')
  await sleep(500)
  is('the text in the newer tab', await until('it is back', () => second.box()), 'newer')
  is('what the older one sent', await second.inner(() => document.body.innerText.includes('from the one before')), false)
})

await check('an older tab that was away does not take the place of the newer one', async () => {
  const older = await browser.open(pathToFileURL(await rig('more')).href)
  await until('it has the agent', () => older.inner(() => document.querySelectorAll('#agents button').length > 0))
  // It loses Rig, and hears of nothing.
  await older.outer(() => { window.real = fetch; window.fetch = () => Promise.reject(new TypeError('away')) })
  const newer = await browser.open(pathToFileURL(await rig('more')).href)
  await until('the newer one has the agent', () => newer.inner(() => document.querySelectorAll('#agents button').length > 0))
  await older.outer(() => { window.fetch = real })
  await sleep(5000)
  is('the newer one', await newer.bar(), '')
  is('the older one says so', (await older.bar()).includes('newer tab'), true)
})

/** What the policy of the page in use blocked of the extension, by the files that Firefox names. */
const blocked = tab => until('the extension is blocked', () => tab.inner(() => { const files = JSON.parse(document.documentElement.dataset.blocked ?? '[]'); return files.length > 1 && files }))
await check('a page that an agent made stays though an extension puts scripts into it', async () => {
  const newest = await browser.open(pathToFileURL(await rig('more')).href)
  await until('it has the agent', () => newest.inner(() => document.querySelectorAll('#agents button').length > 0))
  Object.assign(tab, newest)
  await tried(color('rgb(0, 70, 90)')(shipped))
  await offered()
  await change('rgb(0, 70, 90)')
  await browser.install(fileURLToPath(new URL('drivers/extension', import.meta.url)))
  await press('F5')
  await sleep(500)
  await until('a page is there', () => tab.inner(() => document.querySelectorAll('#agents button').length > 0))
  console.log(`      blocked: ${await blocked(tab)}`)
  await sleep(2000)
  is('the page', await shown(), 'rgb(0, 70, 90)')
  is('the bar', await tab.bar(), '')
})
await check('a page that breaks its policy itself is still refused beside that extension', async () => {
  const own = {
    'a script by its text': "document.body.append(Object.assign(document.createElement('script'), { textContent: '1' }))",
    'a picture from elsewhere': "document.body.append(Object.assign(new Image(), { src: 'http://127.0.0.1:1/a.png' }))",
  }
  for (const [what, text] of Object.entries(own)) {
    const why = await tried(more(text)(shipped))
    if (!why.includes('does not allow')) throw new Error(`${what}: ${why}`)
  }
  const files = { ...shipped, 'index.html': shipped['index.html'].replace('</body>', '<script>1</script></body>') }
  const why = await tried(files)
  if (!why.includes('does not allow inline')) throw new Error(`in the HTML: ${why}`)
})

await browser.close()
await rm(folder, { recursive: true, force: true })
console.log(failed.length ? `WRONG in all: ${failed.length}: ${failed.join('; ')}` : 'ok    all of it')
process.exit(failed.length ? 1 : 0)
