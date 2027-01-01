// The keys and the mouse of a person, through the X server of $DISPLAY and
// x.py. No browser can tell them from real ones, and it takes what is its own.
import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { sleep } from '../seam/play.js'
import { ANSWER } from './page.js'

let x
/** Asks the X server, one thing after the other. */
export function screen(...what) {
  if (!x) {
    const child = spawn('/usr/bin/python3', [fileURLToPath(new URL('x.py', import.meta.url))], { stdio: ['pipe', 'pipe', 'inherit'] })
    const waiting = []
    createInterface({ input: child.stdout }).on('line', line => waiting.shift()(JSON.parse(line)))
    child.unref()
    x = what => new Promise(resolve => { waiting.push(resolve); child.stdin.write(`${JSON.stringify(what)}\n`) })
  }
  return x(what).then(({ value, error }) => { if (error) throw new Error(`The screen: ${error}`); return value })
}
/** The window that has the keys. */
let front = null

const NAMES = { ArrowUp: 'Up', ArrowDown: 'Down', ArrowLeft: 'Left', Enter: 'Return', Space: 'space', ' ': 'space', Control: 'Control_L', Alt: 'Alt_L', '-': 'minus', '.': 'period' }
export const named = chord => (chord.length > 1 ? chord.split('+') : [chord]).map((name, i, all) => NAMES[name] ?? (all.length > 1 && name.length === 1 ? name.toLowerCase() : name))

/** The window that is there and was not among `known`, `size` large, or a rejection once `over()`. */
export async function newWindow(known, size, over, patience = 20_000) {
  let id
  for (const end = performance.now() + patience; id === undefined; await sleep(10)) {
    id = (await screen('windows')).find(id => !known.includes(id))
    if (over() || performance.now() > end) throw new Error('It has no window')
  }
  const window = {
    id,
    async raise() { if (front !== id) { await screen('front', id, ...size); front = id } },
    async fit(width, height) { if (size[0] !== width || size[1] !== height) { size = [width, height]; front = null; await window.raise() } },
  }
  front = null // an id may come back after its window went
  await window.raise()
  return window
}

/** When a page was last put in front. */
export const fronted = { at: 0 }
/** Clicks that reached no page, and were made again: how long after such a change, in ms. A person would notice each. */
export const lost = []

/** What a driver calls `view`. `corner()` is where the page begins on the screen, and `notch` how far one turn of the wheel goes. */
export function screenView({ evaluate, window, notch, corner = () => [0, 0] }) {
  /** Does `act`, and waits until the page has heard `n` more events of this name. */
  async function heard(name, n, act, patience = ANSWER) {
    const now = () => evaluate(name => window.__seen[name], name)
    const before = await now()
    await window.raise()
    await act()
    for (const end = performance.now() + patience; await now() < before + n; await sleep(5)) if (performance.now() > end) throw new Error(`The page heard no ${name}`)
  }
  const at = (x, y) => [x + corner()[0], y + corner()[1]]
  const turns = by => Math.sign(by) * Math.max(1, Math.round(Math.abs(by) / notch))
  const view = {
    evaluate,
    async click(selector) {
      const at = await evaluate(selector => { const { x, y, width, height } = document.querySelector(selector).getBoundingClientRect(); return [x + width / 2, y + height / 2] }, selector)
      await view.mouse.click(...at)
    },
    keyboard: {
      /** At once, without a question to the page: for measuring, and for keys the browser keeps. */
      strike: async chord => { await screen('keys', named(chord)) },
      press: chord => heard('keydown', named(chord).length, () => screen('keys', named(chord))),
      type: text => heard('keydown', text.length, () => screen('keys', ...[...text].map(named))),
    },
    mouse: {
      move: async (x, y) => { await window.raise(); await screen('move', ...at(x, y)) },
      async click(x, y) {
        const press = async () => { await screen('move', ...at(x, y)); await screen('click') }
        for (let tries = 0; ; tries++) {
          const from = Date.now()
          try { return await heard('click', 1, press, 700) } catch (error) { if (tries === 2) throw error }
          lost.push(from - fronted.at)
        }
      },
      spin: async (_, by) => { await screen('wheel', turns(by)) },
      wheel: (_, by) => heard('wheel', 1, () => screen('wheel', turns(by))),
    },
  }
  return view
}
