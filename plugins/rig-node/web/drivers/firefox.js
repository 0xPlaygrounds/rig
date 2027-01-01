// The Firefox that is installed, in a window of its own under an X server. Keys
// and clicks go through that server, so it cannot tell them from a person's.
// What a page holds is asked through its own remote agent, with every setting
// that keeps pages apart as it is shipped.
import { spawn } from 'node:child_process'
import { readFileSync, readdirSync } from 'node:fs'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { sleep, within } from '../seam/play.js'

/** What it would ask or tell a person at its first start, and no more. */
const QUIET = {
  'browser.aboutwelcome.enabled': false, 'browser.preonboarding.enabled': false, 'trailhead.firstrun.didSeeAboutWelcome': true,
  'browser.shell.checkDefaultBrowser': false, 'browser.startup.homepage_override.mstone': 'ignore', 'browser.sessionstore.resume_from_crash': false,
  'datareporting.policy.dataSubmissionPolicyBypassNotification': true, 'datareporting.healthreport.uploadEnabled': false, 'app.normandy.enabled': false, 'app.shield.optoutstudies.enabled': false,
  // Or the remote agent changes settings for tests.
  'remote.prefs.recommended': false,
}
const NAMES = { Enter: 'Return', ' ': 'space', '-': 'minus', '.': 'period', ArrowLeft: 'Left', Control: 'Control_L' }
const named = chord => (chord.length > 1 ? chord.split('+') : [chord]).map((name, i, all) => NAMES[name] ?? (all.length > 1 && name.length === 1 ? name.toLowerCase() : name))

/** Starts it with `address`, which can be a file. */
export async function firefox(address) {
  const helper = spawn('/usr/bin/python3', [fileURLToPath(new URL('x.py', import.meta.url))], { stdio: ['pipe', 'pipe', 'inherit'] })
  const answers = []
  createInterface({ input: helper.stdout }).on('line', line => answers.shift()(JSON.parse(line)))
  const screen = async (...what) => {
    const { value, error } = await new Promise(resolve => { answers.push(resolve); helper.stdin.write(`${JSON.stringify(what)}\n`) })
    if (error) throw new Error(`The screen: ${error}`)
    return value
  }

  const home = await mkdtemp(join(tmpdir(), 'firefox-'))
  const profile = join(home, 'profile')
  await mkdir(profile)
  await writeFile(join(profile, 'user.js'), Object.entries(QUIET).map(([name, value]) => `user_pref(${JSON.stringify(name)}, ${JSON.stringify(value)});\n`).join(''))
  const errors = []
  const child = spawn('firefox', ['--new-instance', '--profile', profile, '--remote-debugging-port', '0', address], { env: { ...process.env, HOME: home }, stdio: ['ignore', 'ignore', 'pipe'] })
  const at = await within(90_000, new Promise((resolve, reject) => {
    child.once('error', reject)
    createInterface({ input: child.stderr }).on('line', line => { errors.push(line); if (errors.length > 40) errors.shift(); const found = /WebDriver BiDi listening on (ws:\S+)/.exec(line); if (found) resolve(found[1]) })
  }), 'Firefox did not say where it listens')
  const socket = new WebSocket(`${at}/session`)
  await within(10_000, new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = () => reject(new Error('Firefox did not let us in')) }), 'Firefox did not answer')
  const asked = new Map()
  let count = 0
  socket.onmessage = ({ data }) => {
    const { id, result, error, message } = JSON.parse(data)
    const { resolve, reject } = asked.get(id) ?? {}
    asked.delete(id)
    if (error) reject?.(new Error(`${error}: ${message}`))
    else resolve?.(result)
  }
  const bidi = (method, params = {}) => within(20_000, new Promise((resolve, reject) => { asked.set(++count, { resolve, reject }); socket.send(JSON.stringify({ id: count, method, params })) }), `Firefox did not answer ${method}`)
  await bidi('session.new', { capabilities: {} })

  let window
  for (const end = Date.now() + 20_000; window === undefined; await sleep(50)) {
    [window] = await screen('windows')
    if (Date.now() > end) throw new Error('Firefox has no window')
  }
  await screen('front', window, 1000, 800)

  /** Runs `run` in a page or a frame, and gives what it returns. */
  async function evaluate(context, run, ...values) {
    const expression = `(async () => JSON.stringify(await (${run})(...${JSON.stringify(values)}) ?? null))()`
    const { type, result, exceptionDetails } = await bidi('script.evaluate', { expression, target: { context }, awaitPromise: true, resultOwnership: 'none' })
    if (type !== 'success') throw new Error(exceptionDetails.text)
    return JSON.parse(result.value)
  }

  /** A tab by its id. */
  const tabOf = context => {
    const tab = {
      context,
      /** In the page of the tab itself. */
      outer: (run, ...values) => evaluate(context, run, ...values),
      /** In the version of the page that is in use. */
      async inner(run, ...values) { return tab.within(await tab.outer(() => document.querySelector('iframe.shown')?.src ?? null), run, ...values) },
      /** In the frame that has `src`. */
      async within(src, run, ...values) {
        const { contexts: [{ children }] } = await bidi('browsingContext.getTree', { root: context })
        const frame = children.find(({ url }) => url === src)
        if (!src || !frame) throw new Error('No page is in use')
        return evaluate(frame.context, run, ...values)
      },
      front: () => bidi('browsingContext.activate', { context }),
      async click(selector, where = tab.inner) {
        const [x, y] = await where(selector => {
          const { x, y, width, height } = document.querySelector(selector).getBoundingClientRect()
          return [mozInnerScreenX + x + width / 2, mozInnerScreenY + y + height / 2]
        }, selector)
        await screen('move', x, y)
        await screen('click')
      },
      box: () => tab.inner(() => document.querySelector('textarea:not([hidden])').value),
      bar: () => tab.outer(() => { const bar = document.getElementById('bar'); return bar.hidden ? '' : bar.innerText }),
    }
    return tab
  }
  const { contexts: [{ context }] } = await bidi('browsingContext.getTree')
  const family = () => {
    const children = new Map()
    for (const pid of readdirSync('/proc').filter(name => /^\d+$/.test(name))) try {
      const stat = readFileSync(`/proc/${pid}/stat`, 'utf8')
      const parent = Number(stat.slice(stat.lastIndexOf(')') + 2).split(' ')[1])
      children.set(parent, [...children.get(parent) ?? [], Number(pid)])
    } catch { /* it ended meanwhile */ }
    const all = pid => [pid, ...(children.get(pid) ?? []).flatMap(all)]
    return all(child.pid)
  }
  return {
    tab: tabOf(context),
    /** A new tab in front of the others. */
    async open(url) {
      const { context } = await bidi('browsingContext.create', { type: 'tab' })
      await bidi('browsingContext.activate', { context })
      if (url) await bidi('browsingContext.navigate', { context, url, wait: 'none' })
      return tabOf(context)
    },
    press: (...chords) => screen('keys', ...chords.map(named)),
    /** With some time between the letters, as by hand. */
    async type(text, ms = 30) { for (const letter of text) { await screen('keys', named(letter)); await sleep(ms) } },
    async wheel(notches) { await screen('move', 500, 400); await screen('wheel', notches); await sleep(600) },
    /** As when the lid of a laptop is closed for a while. */
    async asleep(ms) {
      const all = family()
      for (const pid of all) process.kill(pid, 'SIGSTOP')
      await sleep(ms)
      for (const pid of all.reverse()) process.kill(pid, 'SIGCONT')
    },
    /** What Firefox says of itself when a tab is silent. */
    async says() {
      const names = Object.entries(Object.groupBy(family().flatMap(pid => { try { return [readFileSync(`/proc/${pid}/cmdline`, 'utf8').split('\0').filter(Boolean).slice(-1)[0].split(' ').at(-1).slice(-20)] } catch { return [] } }), name => name)).map(([name, all]) => `${all.length} ${name}`)
      const tree = await bidi('browsingContext.getTree').then(({ contexts }) => contexts.map(({ url, children }) => `${url} (${children?.length ?? 0})`), error => error.message)
      const shot = await bidi('browsingContext.create', { type: 'tab' }).then(({ context }) => evaluate(context, () => 'a new tab answers'), error => `a new tab: ${error.message}`)
      // Where the main thread of each process that shows a page waits.
      const waits = family().flatMap(pid => { try { return readFileSync(`/proc/${pid}/cmdline`, 'utf8').includes('isForBrowser') ? [`${pid} ${readFileSync(`/proc/${pid}/wchan`, 'utf8')} ${readFileSync(`/proc/${pid}/stat`, 'utf8').split(') ')[1][0]}`] : [] } catch { return [] } })
      return { waits, processes: names, tree, shot, errors: errors.slice(-25) }
    },
    /** Each of its processes: what it is, how long it has worked in all, in seconds, and its memory in MB. */
    busy: () => family().flatMap(pid => { try {
      const stat = readFileSync(`/proc/${pid}/stat`, 'utf8'); const rest = stat.slice(stat.lastIndexOf(')') + 2).split(' ')
      return [{ pid, name: readFileSync(`/proc/${pid}/comm`, 'utf8').trim(), worked: (Number(rest[11]) + Number(rest[12])) / 100, memory: Math.round(Number(rest[21]) * 4096 / 1e6) }]
    } catch { return [] } }),
    /** At once, with all it started, also if it hangs. */
    kill() { for (const pid of family().reverse()) try { process.kill(pid, 'SIGKILL') } catch { /* it ended meanwhile */ } helper.kill() },
    async close() {
      const ended = new Promise(resolve => { child.once('exit', resolve) })
      child.kill('SIGTERM')
      await within(5000, ended, 'It did not end').catch(() => child.kill('SIGKILL'))
      helper.kill()
      await rm(home, { recursive: true, force: true }).catch(() => {})
    },
  }
}
