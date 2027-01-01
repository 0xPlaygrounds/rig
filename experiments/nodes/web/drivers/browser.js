// A client in a browser of its own, so that one that hangs takes nothing with
// it. Input goes through the browser as a person's does, not as made-up events.
import { readFile } from 'node:fs/promises'
import * as playwright from 'playwright'
import { sleep, within } from '../seam/play.js'
import { START, pageOf } from './page.js'

const HOME = 'https://rig.invalid/'
/** PR 3951's: nothing from anywhere else, so nowhere to send what it is told. */
const POLICY = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-src 'none'"
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript; charset=utf-8', css: 'text/css; charset=utf-8' }
const host = await readFile(new URL('../seam/host.js', import.meta.url), 'utf8')

/** A page in `browser`, closed by `end`. */
async function openPage(browser, files, end) {
  const context = await browser.newContext({ viewport: { width: 1000, height: 700 }, serviceWorkers: 'block' })
  let ended = false
  const close = () => { ended = true; return end(context) }
  try {
    const [said, faults] = [[], []]
    let ready = false
    let marked = 0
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
    const fault = () => { if (faults.length) throw new Error(faults[0]) }
    await within(START, view.goto(`${HOME}index.html`, { waitUntil: 'commit' }), 'It did not load')
    for (const end = performance.now() + START; !ready; await sleep(20)) {
      fault()
      if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
    }
    return pageOf({ said, faults, evaluate: (run, value) => view.evaluate(run, value), view, close, context, marked: () => marked })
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
