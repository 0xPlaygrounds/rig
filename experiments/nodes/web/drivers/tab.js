// A client in a tab of the browser a person already has, served by tab/. Frames
// are all there is: one in use, and those on trial under it. On trial nobody can
// press a real key, so the keys are made up in the page. In use they are real.
import { spawn } from 'node:child_process'
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { sleep, within } from '../seam/play.js'
import { opener } from '../tab/open.js'
import { serveTab } from '../tab/server.js'
import { memory } from '../bench/processes.js'
import { ANSWER, START, pageOf } from './page.js'
import { fronted, newWindow, screen, screenView } from './screen.js'
import { probe } from './servo.js'

const [WIDTH, HEIGHT] = [1000, 700]
/** About how far Firefox scrolls for a notch. */
const NOTCH = 80
/** Nothing but what it would ask or tell a person at its first start. The rest is as it is shipped. */
const QUIET = {
  'browser.aboutwelcome.enabled': false, 'browser.preonboarding.enabled': false, 'trailhead.firstrun.didSeeAboutWelcome': true,
  'browser.shell.checkDefaultBrowser': false, 'browser.startup.homepage_override.mstone': 'ignore', 'browser.sessionstore.resume_from_crash': false,
  'datareporting.policy.dataSubmissionPolicyBypassNotification': true, 'datareporting.healthreport.uploadEnabled': false, 'app.normandy.enabled': false, 'app.shield.optoutstudies.enabled': false,
}

/** A Firefox as it is installed, with a profile of its own and real keys, showing `what`. */
async function installed(what) {
  const home = await mkdtemp(join(tmpdir(), 'firefox-'))
  const profile = join(home, 'profile')
  await mkdir(profile)
  await writeFile(join(profile, 'user.js'), Object.entries(QUIET).map(([name, value]) => `user_pref(${JSON.stringify(name)}, ${JSON.stringify(value)});\n`).join(''))
  const known = await screen('windows')
  let over = false
  const child = spawn(process.env.FIREFOX ?? 'firefox', ['--new-instance', '--profile', profile, what], { env: { ...process.env, HOME: home }, stdio: 'ignore' })
  child.on('error', () => { over = true })
  const ended = new Promise(resolve => { child.once('exit', () => { over = true; resolve() }) })
  const close = async () => { if (!over) { child.kill('SIGTERM'); await within(START, ended, 'It did not end').catch(() => child.kill('SIGKILL')) } }
  try { return { window: await newWindow(known, [WIDTH, HEIGHT + 100], () => over, 30_000), close } } catch (error) { await close(); throw error }
}
/** What it takes of the memory with nothing in it. Asked once. */
let blank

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
export function openTab(name) { // without a name the browser as it is installed
  let tab = null
  const heard = new Map()
  let count = 0

  async function start() {
    const server = await serveTab({ heard: ({ frame, action }) => heard.get(frame)?.(action) })
    if (!name) {
      blank ??= (async () => { const empty = await installed('about:blank'); await sleep(3000); const taken = memory(); await empty.close(); return taken })()
      await blank
      const file = await opener(server.address)
      const began = performance.now()
      const browser = await installed(file.path)
      await within(30_000, server.connected, 'The tab never asked for its news').catch(async error => { await browser.close(); throw error })
      return { server, browser, window: browser.window, corner: [0, 0], blank: await blank, began, opened: file.done }
    }
    // Driven by Playwright, whose keys reach no frame that has a process of its own. For what needs none.
    const playwright = await import('playwright')
    const browser = await playwright[name].launch({ firefoxUserPrefs: { 'fission.webContentIsolationStrategy': 1 } })
    const context = await browser.newContext({ viewport: { width: WIDTH, height: HEIGHT } })
    await (await context.newPage()).goto(server.address)
    return { server, browser, context }
  }

  const fronts = []

  /** `trial` has made-up keys, and `beside` is not shown before front(). */
  async function open(files, { trial = false, beside = false } = {}) {
    const its = await (tab ??= start())
    const { server, context, began } = its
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
    /** What reached it of a person, by the clock of the machine. */
    const inputs = []
    let [composing, held] = [false, false]
    const waits = { drawn: [], shown: [], cursor: [] }
    heard.set(id, action => {
      if (action.t === 'ready') ready = true
      else if (action.t === 'took') taken.shift()?.()
      else if (action.t === 'error') faults.push(action.why)
      else if (action.t === 'mark') marked = action.n
      else if (action.t === 'input') { inputs.push(action); composing = action.kind === 'compositionstart' || composing && action.kind !== 'compositionend'; held = action.kind === 'mousedown' || held && action.kind !== 'mouseup' }
      else if (Object.hasOwn(waits, action.t)) waits[action.t].splice(0).forEach(done => done(action.at))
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
    const used = its.window ? screenView({ evaluate, window: its.window, notch: NOTCH, corner: () => its.corner }) : acted
    if (its.window) used.find = async word => {
      const strike = chord => screen('keys', ...chord)
      await its.window.raise()
      await strike([['Control_L', 'f']])
      await sleep(500)
      await strike([...word].map(letter => [letter]))
      await sleep(1000)
      await strike([['Return']])
      await sleep(500)
      await strike([['Escape']])
    }
    const back = (what, message) => within(ANSWER, new Promise(done => { waits[what].push(done); server.say(message) }), 'The page did not answer')
    const close = async () => { server.say({ t: 'close', id }); heard.delete(id); forget() }
    try {
      server.say({ t: 'open', id, src })
      for (const end = performance.now() + START; !ready; await sleep(5)) {
        fault()
        if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
      }
      /** Puts it in front of all others, with the keys. Resolves to when the tab had done so. */
      const front = () => {
        const at = fronted.at = Date.now()
        const shown = back('shown', { t: 'show', id })
        for (const done of fronts.splice(0)) done(at)
        return shown
      }
      if (!trial) {
        if (!beside) await front()
        await within(ANSWER, tell([]), 'The page did not answer')
        await its.opened?.()
        if (its.window) {
          // As large as the page of the other drivers, whatever the browser puts around it.
          let [width, height] = [WIDTH, HEIGHT + 100]
          for (let tries = 0; ; tries++) {
            const [w, h, x, y] = await within(ANSWER, evaluate(() => [innerWidth, innerHeight, mozInnerScreenX, mozInnerScreenY]), 'The page did not answer')
            its.corner = [x, y]
            if (w === WIDTH && h === HEIGHT) break
            if (tries === 20) throw new Error(`The page is ${w} by ${h}`)
            if (tries % 5 === 0) await its.window.fit(width += WIDTH - w, height += HEIGHT - h)
            await sleep(100)
          }
        }
      }
      const more = trial ? {} : {
        front, inputs, id,
        drawn: () => back('drawn', { t: 'pass', id, message: { t: 'draw' } }),
        /** Where the cursor is in its text box, and the way to put it there. */
        cursor: () => back('cursor', { t: 'pass', id, message: { t: 'cursor' } }),
        point(at) { server.say({ t: 'pass', id, message: { t: 'point', at } }) },
        /** Resolves once nobody did anything in it for `ms`, nor holds a button, nor composes a letter. */
        async idle(ms) { while (composing || held || Date.now() - (inputs.at(-1)?.at ?? 0) < ms) await sleep(20) },
      }
      return Object.assign(pageOf({ said, faults, evaluate, view: trial ? acted : used, close, context, marked: () => marked, tell }), { blank: its.blank, began, ...more })
    } catch (error) { await close(); throw error }
  }

  const opens = files => open(files)
  /** Loaded and ready under the one in use, until front(). */
  opens.beside = files => open(files, { beside: true })
  /** Resolves with the time when the next one is sent to the front. */
  opens.nextFront = () => new Promise(done => fronts.push(done))
  /** What reached the tab itself, and so nobody. */
  opens.strays = []
  let pressed = () => {}
  heard.set(0, action => { if (action.t === 'pressed') pressed(); else opens.strays.push(action) })
  /** Offers the new version after `ms`. Resolves `pressed` if the person takes it up, and `done()` takes it back. */
  opens.ask = ms => {
    let timer
    const show = async ready => (await tab).server.say({ t: 'offer', ready })
    const taken = new Promise(done => { pressed = done; timer = setTimeout(show, ms, true) })
    return { pressed: taken, done() { clearTimeout(timer); return show(false) } }
  }
  /** On trial, side by side in the tab where another is in use. */
  opens.together = run => run(files => open(files, { trial: true }))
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
