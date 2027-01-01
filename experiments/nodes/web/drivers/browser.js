// A client in a browser of its own, so that one that hangs takes nothing with
// it. Input goes through the browser as a person's does, not as made-up events.
import { readFile } from 'node:fs/promises'
import * as playwright from 'playwright'
import { sleep, within } from '../seam/play.js'

const HOME = 'https://rig.invalid/'
/** PR 3951's: nothing from anywhere else, so nowhere to send what it is told. */
const POLICY = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-src 'none'"
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript; charset=utf-8', css: 'text/css; charset=utf-8' }
const START = 5000
const ANSWER = 3000
const host = await readFile(new URL('../seam/host.js', import.meta.url), 'utf8')

/** Runs in the page: where `word` is laid out, and where it can be read now. */
function count(word) {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  const nodes = []
  let all = ''
  while (walker.nextNode()) {
    const node = walker.currentNode
    if (nodes.length && nodes.at(-1).node.parentNode !== node.parentNode) all += '\n'
    nodes.push({ node, from: all.length })
    all += node.data
  }
  const place = at => { const { node, from } = nodes.findLast(({ from }) => from <= at); return [node, at - from] }
  let [there, seen] = [0, 0]
  for (let at = all.indexOf(word); at >= 0; at = all.indexOf(word, at + word.length)) {
    const range = document.createRange()
    range.setStart(...place(at))
    const [last, offset] = place(at + word.length - 1)
    range.setEnd(last, offset + 1)
    const box = [...range.getClientRects()].find(({ width, height }) => width && height)
    if (!box) continue
    there++
    const owner = range.startContainer.parentElement
    const top = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2)
    let opacity = 1
    for (let node = owner; node; node = node.parentElement) opacity *= Number(getComputedStyle(node).opacity)
    if (top && owner.contains(top) && opacity > .2) seen++
  }
  return { there, seen }
}

/** Runs in the page: its text by element, what is laid out at all and what can be read now. */
function screen() {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  const [laid, readable] = [[], []]
  while (walker.nextNode()) {
    const node = walker.currentNode
    const text = node.data.trim()
    const range = document.createRange()
    range.selectNodeContents(node)
    const boxes = [...range.getClientRects()].filter(({ width, height }) => width && height)
    if (!text || !boxes.length) continue
    laid.push(text)
    let opacity = 1
    for (let at = node.parentElement; at; at = at.parentElement) opacity *= Number(getComputedStyle(at).opacity)
    const seen = boxes.some(({ x, y, width, height }) => {
      const top = document.elementFromPoint(x + width / 2, y + height / 2)
      return top && node.parentElement.contains(top)
    })
    if (seen && opacity > .2) readable.push(text)
  }
  return { laid, readable }
}

/** Runs in the page: the middle of the smallest control labelled with all of `words`. */
function control(words) {
  const found = [...document.querySelectorAll('button, a, summary, [role=button], [role=tab], [role=option], [role=menuitem]')]
    .map(node => ({ node, box: node.getBoundingClientRect(), label: `${node.innerText} ${node.ariaLabel ?? ''} ${node.title}` }))
    .filter(({ node, box, label }) => box.width && box.height && !node.disabled && words.every(word => label.includes(word)))
    .sort((a, b) => a.box.width * a.box.height - b.box.width * b.box.height)[0]
  return found && [found.box.x + found.box.width / 2, found.box.y + found.box.height / 2]
}

/** Runs in the page: the first text box a person could see, and what it holds. */
function textBox() {
  for (const node of document.querySelectorAll('textarea, input:not([type]), input[type=text], [contenteditable]')) {
    const { x, y, width, height } = node.getBoundingClientRect()
    if (!node.disabled && width > 20 && height > 5) return { at: [x + width / 2, y + height / 2], text: node.value ?? node.innerText }
  }
  return null
}

/** A page in `browser`, closed by `end`. */
async function openPage(browser, files, end) {
  const context = await browser.newContext({ viewport: { width: 1000, height: 700 }, serviceWorkers: 'block' })
  let ended = false
  const close = () => { ended = true; return end(context) }
  try {
    const [said, faults] = [[], []]
    let ready = false
    let [marks, marked] = [0, 0]
    const serve = async route => {
      const request = route.request()
      const path = request.url().startsWith(HOME) ? request.url().slice(HOME.length) : null
      if (path === 'rig') {
        const message = JSON.parse(decodeURIComponent(request.headers()['x-rig']))
        if (message.t === 'ready') ready = true
        else if (message.t === 'error') faults.push(message.why)
        else if (message.t === 'mark') marked = message.n
        else said.push(message)
        return route.fulfill({ status: 200, body: '' })
      }
      const body = path === 'host.js' ? host : Object.hasOwn(files, path ?? '') ? files[path] : null
      if (body === null) return path === null ? route.abort() : route.fulfill({ status: 404, body: '' })
      const headers = { 'content-type': TYPES[path.split('.').at(-1)], 'cache-control': 'no-store', 'content-security-policy': POLICY }
      return route.fulfill({ status: 200, headers, body: path.endsWith('.html') ? `<!doctype html><script src="host.js"></script>${body}` : body })
    }
    // A request can outlive the page that made it.
    await context.route('**/*', route => serve(route).catch(error => { if (!ended) faults.push(`The driver failed: ${error.message}`) }))
    const view = await context.newPage()
    const ask = (run, value) => within(ANSWER, view.evaluate(run, value), 'The page did not answer')
    const fault = () => { if (faults.length) throw new Error(faults[0]) }
    await within(START, view.goto(`${HOME}index.html`, { waitUntil: 'commit' }), 'It did not load')
    for (const end = performance.now() + START; !ready; await sleep(20)) {
      fault()
      if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
    }
    const find = async () => await ask(textBox) ?? Promise.reject(new Error('There is no text box'))
    const page = {
      said, fault, close, view, context,
      tell: messages => ask(messages => window.__take(messages), JSON.stringify(messages)),
      count: word => ask(count, word),
      /** As it is once drawn: a row that was just added cannot be hit before. */
      async screen() { await page.settle(); return ask(screen) },
      /** What a page asks for goes out in order, so all before the mark is here when it is. */
      async settle() {
        const mark = ++marks
        await ask(n => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(() => { window.rig.send({ t: 'mark', n }); done() })))), mark)
        for (const end = performance.now() + ANSWER; marked < mark; await sleep(5)) if (performance.now() > end) throw new Error(`What it asks for does not arrive (${ANSWER} ms)`)
      },
      async press(words) {
        const at = await ask(control, words)
        if (!at) throw new Error(`Nothing is labelled ${words.join(' ')}`)
        await within(ANSWER, view.mouse.click(...at), 'The page did not take a click')
      },
      key: chord => within(ANSWER, view.keyboard.press(chord), 'The page did not take the keys'),
      async write(text) {
        const { at } = await find()
        await within(ANSWER, view.mouse.click(...at), 'The page did not take a click')
        await within(ANSWER, view.keyboard.type(text), 'The page did not take the keys')
      },
      async enter() {
        const { at } = await find()
        await within(ANSWER, view.mouse.click(...at), 'The page did not take a click')
        await within(ANSWER, view.keyboard.press('Enter'), 'The page did not take the keys')
      },
      box: async () => (await find()).text,
    }
    return page
  } catch (error) { await close(); throw error }
}

/** `args` are for the browser, where it is Chrome. */
export const openIn = (name, args = []) => {
  // `chrome` is the one installed here, the rest are Playwright's own.
  const launch = () => name === 'chrome' ? playwright.chromium.launch({ channel: 'chrome', args }) : playwright[name].launch()
  const quit = browser => within(START, browser.close(), 'It did not end').catch(() => {})
  /** A page in a browser of its own, so that one that hangs takes nothing with it. */
  const open = async files => {
    const browser = await launch()
    return openPage(browser, files, () => quit(browser))
  }
  /** Pages that share a browser, each in a context and a process of its own. The browser goes with the last. */
  open.together = async run => {
    const browser = await launch()
    try {
      return await run(files => openPage(browser, files, context => { context.close().catch(() => {}) }))
    } finally { await quit(browser) }
  }
  return open
}
