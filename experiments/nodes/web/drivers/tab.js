// A client in a tab of the browser a person already has, served by tab/. Frames
// are all there is: one in use, and those on trial under it. On trial nobody can
// press a real key, so the keys are made up in the page. In use they are real.
import * as playwright from 'playwright'
import { sleep, within } from '../seam/play.js'
import { serveTab } from '../tab/server.js'
import { memory } from '../bench/processes.js'
import { ANSWER, START, pageOf } from './page.js'
import { probe } from './servo.js'

/** Runs in the page, before its own scripts: what a tab can do in place of a person. */
function acting() {
  // One on trial must not take the keys from the one in which the person types.
  let focused = null
  HTMLElement.prototype.focus = function () { focused = this }
  const box = () => focused ?? document.body
  const press = (key, more) => {
    const init = { key, code: /^[a-z]$/i.test(key) ? `Key${key.toUpperCase()}` : key, bubbles: true, cancelable: true, ...more }
    const taken = !box().dispatchEvent(new KeyboardEvent('keydown', init))
    box().dispatchEvent(new KeyboardEvent('keyup', init))
    return taken
  }
  window.__act = {
    click([x, y]) {
      const at = document.elementFromPoint(x, y)
      if (!at) throw new Error('There is nothing to click')
      const init = { bubbles: true, cancelable: true, clientX: x, clientY: y }
      at.dispatchEvent(new MouseEvent('mousedown', init))
      at.closest('textarea, input, button, [tabindex], [contenteditable]')?.focus()
      at.dispatchEvent(new MouseEvent('mouseup', init))
      at.click()
    },
    type(text) {
      for (const letter of text) {
        if (press(letter)) continue
        const at = box()
        if ('value' in at) at.value += letter
        else at.textContent += letter
        at.dispatchEvent(new InputEvent('input', { bubbles: true, data: letter, inputType: 'insertText' }))
      }
    },
    press(chord) {
      const names = chord.split('+')
      const key = names.pop()
      const taken = press(key, { altKey: names.includes('Alt'), ctrlKey: names.includes('Control'), shiftKey: names.includes('Shift') })
      if (key !== 'Enter' || taken) return
      if (box().localName === 'input') box().form?.requestSubmit()
      else if (box().localName === 'textarea') box().value += '\n'
    },
  }
}

/** One tab for all, as a person has it. */
export function openTab(name) {
  let tab = null
  const heard = new Map()
  let count = 0

  async function start() {
    const server = await serveTab({ heard: ({ frame, action }) => heard.get(frame)?.(action) })
    // As it is shipped: Playwright turns off that each site has a process of its own.
    const firefox = { firefoxUserPrefs: { 'fission.webContentIsolationStrategy': 1 } }
    const browser = await (name === 'chrome' ? playwright.chromium.launch({ channel: 'chrome', args: ['--site-per-process'] }) : playwright[name].launch(firefox))
    const context = await browser.newContext({ viewport: { width: 1000, height: 700 } })
    const view = await context.newPage()
    await sleep(1000)
    // What the browser takes without us.
    const blank = process.platform === 'linux' ? memory() : null
    const began = performance.now()
    await view.goto(server.address)
    return { server, browser, context, view, blank, began }
  }

  async function open(files, trial = false) {
    const { server, view: real, context, blank, began } = await (tab ??= start())
    const id = ++count
    const given = new Map(Object.entries({
      ...files, 'probe.js': `(${probe})();${trial ? `(${acting})()` : ''}\n`,
      'index.html': `<script src="probe.js"></script>\n${files['index.html']}`,
      'app.js': `const rig = window.probed;${files['app.js']}`,
    }))
    const { src, forget } = server.add(given)
    const [said, faults, taken] = [[], [], []]
    const asked = new Map()
    let [ready, marked, asks] = [false, 0, 0]
    heard.set(id, action => {
      if (action.t === 'ready') ready = true
      else if (action.t === 'took') taken.shift()?.()
      else if (action.t === 'error') faults.push(action.why)
      else if (action.t === 'mark') marked = action.n
      else if (action.t === 'probed') {
        const { resolve, reject } = asked.get(action.id) ?? {}
        asked.delete(action.id)
        if (action.error !== undefined) reject?.(new Error(action.error))
        else resolve?.(action.value)
      } else said.push(action)
    })
    const fault = () => { if (faults.length) throw new Error(faults[0]) }
    const tell = messages => new Promise(resolve => { taken.push(resolve); server.say({ t: 'tell', id, messages: JSON.stringify(messages) }) })
    const written = new Map()
    function evaluate(run, value) {
      const source = typeof run === 'function' ? String(run) : run.trim().startsWith('{') ? `() => ${run}` : `() => (${run})`
      if (!written.has(source)) {
        const file = `form${written.size}.js`
        given.set(file, `__form(${JSON.stringify(file)}, (${source}))\n`)
        written.set(source, file)
      }
      const number = ++asks
      const answer = new Promise((resolve, reject) => { asked.set(number, { resolve, reject }) })
      tell([{ t: 'probe', id: number, file: written.get(source), value }])
      return answer
    }
    const act = (name, value) => evaluate(({ name, value }) => window.__act[name](value), { name, value })
    const acted = {
      evaluate,
      click: () => { throw new Error('Only in use') },
      keyboard: { press: chord => act('press', chord), type: text => act('type', text) },
      mouse: { click: (x, y) => act('click', [x, y]), move() {}, wheel() { throw new Error('Only in use') } },
    }
    // The frame fills the tab, so a place in one is a place in the other.
    const used = {
      evaluate, keyboard: real.keyboard, mouse: real.mouse,
      async click(selector) { await real.mouse.click(...await evaluate(selector => { const { x, y, width, height } = document.querySelector(selector).getBoundingClientRect(); return [x + width / 2, y + height / 2] }, selector)) },
    }
    const close = async () => { server.say({ t: 'close', id }); heard.delete(id); forget() }
    try {
      server.say({ t: 'open', id, src })
      for (const end = performance.now() + START; !ready; await sleep(5)) {
        fault()
        if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
      }
      if (!trial) {
        server.say({ t: 'show', id })
        await within(ANSWER, tell([]), 'The page did not answer')
      }
      return Object.assign(pageOf({ said, faults, evaluate, view: trial ? acted : used, close, context, marked: () => marked, tell }), { blank, began })
    } catch (error) { await close(); throw error }
  }

  const opens = files => open(files)
  /** On trial, side by side in the tab where another is in use. */
  opens.together = run => run(files => open(files, true))
  /** Ends the tab and its server, so that the next one begins anew. */
  opens.end = async () => {
    const ended = await tab?.catch(() => null)
    tab = null
    if (!ended) return
    const { server, browser } = ended
    await within(START, browser.close(), 'It did not end').catch(() => {})
    server.close()
  }
  opens.tab = () => tab ??= start()
  return opens
}
