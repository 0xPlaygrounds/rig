// A client in the window of PR 3951, its program as it was built there. It
// shows a directory and passes messages; it has no way to run a script in the
// page. So probe.js, put into the page, runs what this driver writes to files.
// Keys and mouse go through the X server of $DISPLAY. $SERVO_SHELL is the program.
import { spawn } from 'node:child_process'
import { mkdtemp, mkdir, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { sleep, within } from '../seam/play.js'
import { ANSWER, START, pageOf } from './page.js'

const [WIDTH, HEIGHT] = [1000, 700]
/** How far its window scrolls for a notch: NOTCH of its main.rs. */
const NOTCH = 76

/** Runs in the page, before its own scripts. */
export function probe() {
  const { send, listen } = window.rig
  const forms = {}
  const seen = window.__seen = { keydown: 0, click: 0, wheel: 0 }
  for (const name of Object.keys(seen)) addEventListener(name, () => { seen[name]++ }, { capture: true, passive: true })
  window.__form = (file, run) => { forms[file] = run }
  const load = file => new Promise((done, fail) => {
    const script = document.createElement('script')
    Object.assign(script, { src: file, onload: done, onerror: () => fail(new Error(`${file} did not load`)) })
    document.head.append(script)
  })
  async function run({ id, file, value }) {
    try {
      if (!forms[file]) await load(file)
      send({ t: 'probed', id, value: await forms[file](value) })
    } catch (error) { send({ t: 'probed', id, error: String(error?.message ?? error) }) }
  }
  window.probed = Object.freeze({ send, listen: hear => listen(messages => {
    const own = messages.filter(({ t }) => t !== 'probe')
    if (own.length) hear(own)
    for (const message of messages) if (message.t === 'probe') run(message)
  }) })
}

let x
/** Asks the X server, one thing after the other. */
function screen(...what) {
  if (!x) {
    const child = spawn('/usr/bin/python3', [fileURLToPath(new URL('x.py', import.meta.url))], { stdio: ['pipe', 'pipe', 'inherit'] })
    const waiting = []
    createInterface({ input: child.stdout }).on('line', line => waiting.shift()(JSON.parse(line)))
    child.unref()
    x = what => new Promise(resolve => { waiting.push(resolve); child.stdin.write(`${JSON.stringify(what)}\n`) })
  }
  return x(what).then(({ value, error }) => { if (error) throw new Error(`The screen: ${error}`); return value })
}
let front = null

const NAMES = { ArrowUp: 'Up', ArrowDown: 'Down', Enter: 'Return', Space: 'space', ' ': 'space', Control: 'Control_L', Alt: 'Alt_L', '-': 'minus', '.': 'period' }
const named = chord => (chord.length > 1 ? chord.split('+') : [chord]).map((name, i, all) => NAMES[name] ?? (all.length > 1 && name.length === 1 ? name.toLowerCase() : name))

/** Kept, so that only the first start finds no compiled shaders, as for a person. */
let user

/** One process with a window, and the pages it shows one after the other. */
async function startShell() {
  const home = await mkdtemp(join(tmpdir(), 'servo-'))
  user ??= await mkdtemp(join(tmpdir(), 'servo-user-'))
  const known = new Set(await screen('windows'))
  const { PATH, DISPLAY, XAUTHORITY, LANG = 'C.UTF-8' } = process.env
  const child = spawn(process.env.SERVO_SHELL, [], { env: { PATH, DISPLAY, ...XAUTHORITY && { XAUTHORITY }, LANG, HOME: user, XDG_RUNTIME_DIR: home }, stdio: ['pipe', 'pipe', 'ignore'] })
  let hears = () => {}
  let over = false
  child.on('exit', () => { over = true; hears('ended') })
  child.stdin.on('error', () => {})
  createInterface({ input: child.stdout }).on('line', line => hears(JSON.parse(line)))
  let window
  for (const end = performance.now() + 2 * START; window === undefined; await sleep(10)) {
    window = (await screen('windows')).find(id => !known.has(id))
    if (over || performance.now() > end) { child.kill('SIGKILL'); throw new Error('Servo has no window') }
  }
  // Its own size until a page is shown: it hears of no change before, and then keeps the old one.
  let size = [1280, 720]
  const raise = async () => { if (front !== window) { await screen('front', window, ...size); front = window } }
  await raise()
  let version = 0
  const shell = {
    home, raise, pid: child.pid,
    /** Once a page is shown. */
    async fit() { if (size[0] !== WIDTH) { size = [WIDTH, HEIGHT]; front = null; await raise() } },
    over: () => over,
    next: () => ++version,
    say: value => { child.stdin.write(`${JSON.stringify(value)}\n`) },
    hear(listener) { hears = listener },
    async kill() {
      if (front === window) front = null
      if (over) return
      const ended = new Promise(resolve => { child.once('exit', resolve) })
      child.kill('SIGKILL')
      await ended
    },
  }
  return shell
}

async function openPage(shell, files, close) {
  const version = shell.next()
  const dir = join(shell.home, String(version))
  await mkdir(dir)
  const given = {
    ...files, 'probe.js': `(${probe})()\n`,
    'index.html': `<script src="probe.js"></script>\n${files['index.html']}`,
    // The page's own `rig` is the window's, which nothing can replace.
    'app.js': `const rig = window.probed;${files['app.js']}`,
  }
  for (const [name, text] of Object.entries(given)) await writeFile(join(dir, name), text)

  const [said, faults, taken] = [[], [], []]
  const asked = new Map()
  let [ready, shown, marked, count] = [false, false, 0, 0]
  const fail = why => {
    faults.push(why)
    for (const { reject } of [...taken.splice(0), ...asked.values()]) reject(new Error(why))
    asked.clear()
  }
  shell.hear(event => {
    if (event === 'ended') return fail('Servo ended')
    if (typeof event !== 'object') return
    const [[kind, body]] = Object.entries(event)
    if (body.version !== version) return
    if (kind === 'ready') ready = true
    else if (kind === 'shown') shown = true
    else if (kind === 'took') taken.shift()?.resolve()
    else if (kind === 'failed') fail(body.why)
    else if (kind === 'fault') { if (!/ResizeObserver loop/.test(body.why)) faults.push(body.why) }
    else if (kind === 'page') {
      const { action } = body
      if (action.t === 'mark') marked = action.n
      else if (action.t === 'probed') {
        const { resolve, reject } = asked.get(action.id) ?? {}
        asked.delete(action.id)
        if (action.error !== undefined) reject?.(new Error(action.error))
        else resolve?.(action.value)
      } else said.push(action)
    }
  })
  const fault = () => { if (faults.length) throw new Error(faults[0]) }
  const tell = messages => new Promise((resolve, reject) => {
    taken.push({ resolve, reject })
    shell.say({ page: { version, messages: JSON.stringify(messages) } })
  })

  const written = new Map()
  async function evaluate(run, value) {
    const source = typeof run === 'function' ? String(run) : run.trim().startsWith('{') ? `() => ${run}` : `() => (${run})`
    if (!written.has(source)) {
      const file = `form${written.size}.js`
      await writeFile(join(dir, file), `__form(${JSON.stringify(file)}, (${source}))\n`)
      written.set(source, file)
    }
    const id = ++count
    const answer = new Promise((resolve, reject) => { asked.set(id, { resolve, reject }) })
    tell([{ t: 'probe', id, file: written.get(source), value }]).catch(() => {}) // the answer fails with it
    return answer
  }

  /** Does `act`, and waits until the page has heard `n` more events of this name. */
  async function heard(name, n, act) {
    const now = () => evaluate(name => window.__seen[name], name)
    const before = await now()
    await shell.raise()
    await act()
    for (const end = performance.now() + ANSWER; await now() < before + n; await sleep(5)) if (performance.now() > end) throw new Error(`The page heard no ${name}`)
  }
  const notches = by => Math.sign(by) * Math.max(1, Math.round(Math.abs(by) / NOTCH))
  const view = {
    evaluate,
    async click(selector) {
      const at = await evaluate(selector => { const { x, y, width, height } = document.querySelector(selector).getBoundingClientRect(); return [x + width / 2, y + height / 2] }, selector)
      await view.mouse.click(...at)
    },
    keyboard: {
      /** At once, without a question to the page: for measuring. */
      strike: async chord => { await screen('keys', named(chord)) },
      press: chord => heard('keydown', named(chord).length, () => screen('keys', named(chord))),
      type: text => heard('keydown', text.length, () => screen('keys', ...[...text].map(named))),
    },
    mouse: {
      move: async (x, y) => { await shell.raise(); await screen('move', x, y) },
      click: (x, y) => heard('click', 1, async () => { await screen('move', x, y); await screen('click') }),
      spin: async (_, by) => { await screen('wheel', notches(by)) },
      wheel: (_, by) => heard('wheel', 1, () => screen('wheel', notches(by))),
    },
  }

  shell.say({ show: { version, dir } })
  for (const end = performance.now() + START; !ready; await sleep(5)) {
    fault()
    if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
  }
  // It takes the window once it took something.
  await within(ANSWER, tell([]), 'The page did not answer')
  if (!shown) throw new Error('It did not get the window')
  await shell.fit()
  // As large as the page of the other drivers, once it has heard of it.
  for (const end = performance.now() + ANSWER; await within(ANSWER, evaluate(() => innerWidth), 'The page did not answer') !== WIDTH; await sleep(10)) if (performance.now() > end) throw new Error('The window keeps its size')
  return Object.assign(pageOf({ said, faults, evaluate, view, close, context: null, marked: () => marked, tell }), { pid: shell.pid })
}

/** A page in a process of its own. */
export async function open(files) {
  const shell = await startShell()
  try { return await openPage(shell, files, () => shell.kill()) } catch (error) { await shell.kill(); throw error }
}

/** Pages one after the other in one process, as there is one window and one keyboard. One that fails takes the process with it. */
open.together = async run => {
  let shell = null
  let free = Promise.resolve()
  try {
    return await run(async files => {
      const before = free
      let release
      free = new Promise(resolve => { release = resolve })
      await before
      try {
        if (!shell || shell.over()) shell = await startShell()
        const page = await openPage(shell, files, async () => {
          try { page.fault(); await page.settle() } catch { await shell.kill() }
          release()
        })
        return page
      } catch (error) { await shell?.kill(); release(); throw error }
    })
  } finally { await shell?.kill() }
}
