// The tab authenticates itself and Rig to each other, hosts the editable
// interface in a separate frame and passes JSON between it and Rig. Until
// Rig has what the person did, it is here in `stream`, and nowhere else.
import { desktop } from './desktop.js'
import { open } from './page.js'
import { rehearse, sleep } from './play.js'
import { Stream } from './stream.js'
import { trial } from './trial.js'

const bar = document.getElementById('bar'), strip = document.getElementById('strip')
document.getElementById('back').onclick = goBack
strip.onmousedown = bar.onmousedown = event => event.preventDefault()
/** Says something above the page, with a button for each thing one can do: [what it says, what it does]. */
function note(text, ...acts) {
  bar.replaceChildren(text, ...acts.map(([textContent, onclick]) => Object.assign(document.createElement('button'), { textContent, onclick, tabIndex: -1 })))
  bar.hidden = !text
}

// --- Rig

const bytes = text => new TextEncoder().encode(text)
const hex = buffer => [...new Uint8Array(buffer)].map(byte => byte.toString(16).padStart(2, '0')).join('')
/** The proof that `who` has the key, for this address and the words of both. */
async function proof(key, who, word, other) {
  const secret = await crypto.subtle.importKey('raw', bytes(key), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'])
  return hex(await crypto.subtle.sign('HMAC', secret, bytes([who, location.host, word, other].map(part => `${part}\0`).join(''))))
}
const ask = (path, body, headers) => fetch(path, { method: 'POST', headers, body: JSON.stringify(body) })
const post = async (...asked) => {
  const answer = await ask(...asked)
  return answer.ok ? answer.json() : null
}
const say = async (...messages) => token && await post('say', messages, { 'x-rig-token': token }).catch(() => null)

let token = null
let build = null
/** Ends the line on which Rig tells what is new. */
let line = null
const stream = new Stream(hex(crypto.getRandomValues(new Uint8Array(16))))
let under = false
let soon = null
/** How long what is typed waits for more, in ms. A crash of the window takes that much of it, and each time the whole draft is written to the disk. */
const TYPING = 100
/** Tells Rig what the person did, at once or together with what comes in the next moment. */
function deliver(wait = 0) { if (!wait) flush(); else soon ??= setTimeout(flush, wait) }
async function flush() {
  clearTimeout(soon)
  soon = null
  if (under || !token) return
  under = true
  let most
  try {
    for (let batch; token && (batch = stream.batch(Date.now(), most));) {
      const answer = await ask('did', batch, { 'x-rig-token': token })
      if (answer.ok) { stream.taken((await answer.json()).taken); tellPending() }
      else if (answer.status === 403) token = null
      else if (answer.status === 507) { note('Rig cannot save what you write: its disk takes nothing.'); await sleep(1000) }
      // Too long, or not to be read. It must not hold up what comes after it.
      else if (batch.did.length > 1) most = 1
      else { stream.taken(batch.first); note('Something you wrote is too long to be kept.') }
      if (answer.ok && !stream.presses) break
    }
  } catch { token = null }
  under = false
  // Without the key to speak there is no use in listening. What may still come is that another tab is in use.
  if (!token) setTimeout(line => line?.abort(), 500, line)
  else if (stream.held.length) deliver(TYPING)
}
/** Resolves to whether Rig has all that was done until now. */
async function delivered() {
  const last = stream.first + stream.held.length
  deliver()
  for (const end = performance.now() + 5000; performance.now() < end; await sleep(20)) if (token && stream.first >= last) return true
  return false
}
/** What the page before this one in the tab had for Rig, if it was not told any more. Nothing is done here before Rig has that. */
async function inherits() {
  const left = JSON.parse(sessionStorage.getItem('left'))
  if (!left) return
  // A browser brings a tab back after days too, and a message is wanted for a minute.
  const { now, did, ...rest } = left
  const since = did.map(action => 'age' in action ? { ...action, age: action.age + Date.now() - now } : action)
  const answer = await ask('did', { ...rest, did: since }, { 'x-rig-token': token })
  // 507: the disk takes nothing now. 403: a newer tab is in use.
  if (answer.status !== 507 && answer.status !== 403) sessionStorage.removeItem('left')
}
addEventListener('pagehide', () => { if (stream.held.length && !moved) sessionStorage.setItem('left', JSON.stringify({ now: Date.now(), ...stream.batch(Date.now(), Infinity) })) })
addEventListener('beforeunload', event => { if (!token && !moved && stream.held.length) event.preventDefault() })

/** Lets each side prove itself. Resolves to why not, or null. */
async function greet() {
  // Its own. What is kept for all tabs is that of the newest one, which an older one must not use.
  const newest = localStorage.getItem('key')
  const key = sessionStorage.getItem('key') ?? newest
  if (!key) return 'lost'
  const word = hex(crypto.getRandomValues(new Uint8Array(32)))
  const theirs = await post('hello', { word })
  if (!theirs) return 'lost'
  // First they, or a program that took this address would learn something.
  if (theirs.proof !== await proof(key, 'rig', word, theirs.other)) return newest && theirs.proof === await proof(newest, 'rig', word, theirs.other) ? 'older' : 'stranger'
  const let_in = await post('prove', { word, other: theirs.other, proof: await proof(key, 'tab', word, theirs.other) })
  if (!let_in) return 'lost'
  token = let_in.token
  // Rig was updated.
  if (build !== null && build !== let_in.build && await delivered()) { location.reload(); await new Promise(() => {}) }
  build = let_in.build
  return null
}

let machines
const hear = {
  machines(message) { machines = message; if (live) tell([machines]) },
  tell({ messages }) { tell(withHeld(messages)) },
  all({ messages }) {
    if (live) tell(withHeld(messages))
    else trying = first(withHeld(messages)).catch(error => note(`No page works: ${error.message}`))
  },
  pages({ list }) { [pages, tried, offered] = [list, null, null] },
  offer(version) { offered = version.src; trying = trying.then(() => tries(version)) },
  moved() {
    desktop.watch(null, null)
    moved = true
    // It sends nothing any more.
    live?.close()
    live = null
    strip.hidden = true
  },
}
let moved = false

/** Tells the page in use. One that says nothing is asked once more, as the machine may just have been asleep. */
async function tell(messages) {
  const page = live
  if (!page) return
  try { await page.tell(messages) } catch (error) {
    if (error.silent && await page.ask('alive').catch(() => false)) return
    if (page === live) { if (error.silent) revive(error); else fails(error) }
  }
}

/** A page that says nothing any more: its process may have died, which no browser tells. The tab is loaded anew, and only one that is silent again soon after is taken for broken. */
function revive(error) {
  const last = Number(sessionStorage.getItem('revived'))
  if (Date.now() - last < 60_000) return fails(error)
  sessionStorage.setItem('revived', Date.now())
  location.reload()
}
setInterval(async () => {
  const page = live
  if (!page || !visible()) return
  const lives = () => page.ask('alive').catch(() => false)
  // Twice, as the machine may just have been asleep.
  if (!await lives() && !await lives() && page === live && visible()) revive(new Error('The page did not answer'))
}, 5000)

/** The agent in sight, and what Rig said last of the messages to it. */
let [target, pending] = [null, []]
const names = new Map()
/** The same, and those that Rig has not taken. */
function waiting() {
  const why = token ? null : 'Rig is away, and this is not saved yet'
  const held = stream.messages(target).filter(({ id }) => pending.every(one => one.id !== id))
  return [...pending, ...held.map(one => ({ ...one, state: token ? 'sending' : 'waits', why, sends: false }))]
}
const tellPending = () => { if (target !== null) tell([{ t: 'pending', target, pending: waiting() }]) }
function withHeld(messages) {
  for (const message of messages) {
    if (message.t === 'world') for (const { target, name } of message.agents) names.set(target, name)
    if (message.t === 'chat') target ??= message.target
    if ((message.t === 'chat' || message.t === 'pending') && message.target === target) { ({ pending } = message); message.pending = waiting() }
  }
  desktop.watch(target, token, messages)
  return messages
}

/** What a page asks for. */
function asked(action) {
  if (action.t === 'desktop') return desktop.toggle()
  if (action.t === 'back') return goBack()
  if (action.t === 'zoom') return sized(action.by ? size * 1.1 ** action.by : 14.67)
  if (action.t === 'dismiss' && stream.takesBack(action.id)) return tellPending()
  stream.did(action, Date.now())
  if (action.t === 'show') { [target, pending] = [action.target, []]; desktop.watch(target, token) }
  if (action.t === 'show' || action.t === 'prompt') tellPending()
  if (!token) away()
  deliver(action.t === 'draft' || action.t === 'place' ? TYPING : 0)
}

/** What the page asks the node for, also while it is opened, and its answer. One that is lost on the way is asked again under the same id, so that nothing is done twice. */
async function calls({ n, target, request }, page) {
  const body = { id: crypto.randomUUID(), page: page.digest ?? '', target, request }
  const end = Date.now() + 15_000
  let answer = null
  if (request?.op === 'session' && ['close', 'end'].includes(request.action)) {
    // A fresh tab can ask before its first action. It has none of the last tab's file trays.
    if (stream.first === 1 && !stream.held.length) asked({ t: 'files', target, count: 0 })
    if (!await delivered()) answer = { error: { why: 'refused', text: 'Rig has not saved your drafts. Try again.' } }
  }
  for (let wait = 200; answer === null && page.frame.isConnected; wait = Math.min(2 * wait, 2000)) {
    const from = token && await ask('call', body, { 'x-rig-token': token }).catch(() => null)
    if (from?.ok) answer = await from.json().catch(() => null)
    else if (from && from.status !== 503 && from.status !== 403) answer = { error: { why: 'invalid', text: from.status === 413 ? 'That is too long.' : 'Rig did not take that.' } }
    if (answer === null && Date.now() > end) answer = { error: { why: 'uncertain', text: 'Rig did not answer. It is not known whether that was done.' } }
    if (answer === null) await sleep(wait)
  }
  page.ask('answered', { n, answer }).catch(() => {})
}

/** What is what in code that the page shows, also while it is opened. It is found in a worker, so that nobody waits who types. */
const painting = new Map()
let painter = null
let painted = 0
function paints({ id, named, text }, page) {
  const tells = pieces => page.tell([{ t: 'painted', id, pieces }]).catch(() => {})
  if (typeof named !== 'string' || typeof text !== 'string') return tells(null)
  if (!painter) {
    painter = new Worker('painter.js', { type: 'module' })
    painter.onmessage = ({ data }) => { const it = painting.get(data.id); painting.delete(data.id); clearTimeout(it?.late); it?.tells(data.pieces) }
    painter.onerror = givesUp
  }
  painting.set(++painted, { tells, late: setTimeout(givesUp, 8000) })
  painter.postMessage({ id: painted, named, text })
}
/** A text can hold anything, also what a grammar never ends with. Then those that wait stay plain, and the next one gets a new worker. */
function givesUp() {
  painter?.terminate()
  painter = null
  for (const { tells, late } of painting.values()) { clearTimeout(late); tells(null) }
  painting.clear()
}

/** Says what becomes of what the person does now. */
function away() {
  desktop.watch(null, null)
  note(stream.held.length ? 'Rig is away. What you wrote since is not saved yet.' : 'Rig is restarting. You can go on writing.')
  tellPending()
}

async function listen() {
  await inherits()
  line = new AbortController()
  const news = await fetch('news', { headers: { 'x-rig-token': token }, signal: line.signal })
  if (!news.ok) return
  note('')
  deliver()
  const reader = news.body.pipeThrough(new TextDecoderStream()).getReader()
  let rest = ''
  for (let part; !(part = await reader.read()).done;) {
    const lines = (rest + part.value).split('\n')
    rest = lines.pop()
    for (const line of lines) { const message = JSON.parse(line); hear[message.t]?.(message) }
  }
}

// --- versions of the interface. Each has a frame of its own.

/** The one in use. A tab never has another over it: in Firefox that lost clicks, also long after. */
let live = null
/** What a tab can open, each with { src, digest }: what was in use last, the one before that, and what is built in. */
let pages = []
let trying = Promise.resolve()
/** What the page in use can do here. One that is not yet, or no more, can do nothing. */
const inUse = {
  calls,
  asked(action, page) {
    if (action.t === 'paint') return paints(action, page)
    if (page === live) asked(action)
  },
  fails(error, page) { if (page === live) fails(error) },
  floods(page) { if (page === live) floods() },
}

/** Opens what was in use last, or the next one that works. */
async function first(messages) {
  let problem = new Error('there is none')
  for (const page of pages) {
    let opened
    try {
      opened = await open(page.src, inUse)
      await opened.ask('size', size)
      await opened.tell(messages)
      await opened.ask('alive')
      opened.fault()
    } catch (error) {
      await opened?.close()
      problem = error
      failed(page.digest, error.message)
      continue
    }
    live = opened
    live.digest = page.digest
    strip.hidden = live.digest === pages.at(-1).digest
    live.frame.className = 'shown'
    live.frame.focus()
    if (machines) tell([machines])
    tell([{ t: 'versions', back: !!another() }])
    if (page !== pages[0]) { say({ use: page.digest }); note(`The last page failed: ${problem.message}`) }
    const cursor = sessionStorage.getItem('cursor')
    sessionStorage.removeItem('cursor')
    if (cursor) live.ask('point', JSON.parse(cursor)).catch(() => {})
    say('all') // the state may have moved while it was told
    return
  }
  throw problem
}

/** Loads the tab anew with another version. What was typed, the cursor and the place are there again after it. */
async function change(version) {
  const cursor = await live?.ask('cursor').catch(() => null) // one that hangs does not say
  try { if (cursor) sessionStorage.setItem('cursor', JSON.stringify(cursor)) } catch (error) { console.error(error) }
  await sleep(300) // the page says where one reads once one rests
  // Not all that the page asks for, which may never end, but what it did until now.
  const answer = await delivered() && await say({ use: version.digest })
  if (answer && !answer.failed) return location.reload()
  sessionStorage.removeItem('cursor')
  note(`The page was not changed: ${answer?.failed ?? 'Rig did not answer'}.`, ['Try again', () => change(version)])
}

const visible = () => document.visibilityState === 'visible'
/** The last one that was tried, so that none is tried twice. */
let tried = null
/** Where the last one that Rig offered is. Each offer has a place of its own. */
let offered = null
/** Tries a version out of sight, and offers it if it passes. It is the person who changes to it. */
async function tries({ src, digest }) {
  if (src !== offered || digest === live?.digest || digest === tried) return
  tried = digest
  note('') // what was offered before is older
  for (;;) {
    // A browser draws nothing in a tab that is not seen.
    while (!visible()) await new Promise(done => document.addEventListener('visibilitychange', done, { once: true }))
    let hidden = false
    const hides = () => { hidden = true }
    document.addEventListener('visibilitychange', hides)
    const why = await rehearse(() => open(src), trial, Math.floor(Math.random() * 1e6))
    document.removeEventListener('visibilitychange', hides)
    if (hidden) continue
    if (src !== offered) return // Rig began anew meanwhile, or offers a newer one
    say({ tried: { digest, why, src } })
    if (why === null) note('A new version of this page is ready. It can write to your agents as you.', ['Change to it', () => change({ digest })])
    return
  }
}
/** It is not offered again until somebody changes it. */
const failed = (digest, why) => say({ tried: { digest, why } })
const another = () => pages.find(({ digest }) => digest !== live?.digest)
/** The way back from a page that works and is no good. It is here and asks nothing of that page. */
function goBack() {
  const [one, builtIn] = [another(), pages.at(-1)]
  if (!one) return note('There is no other version of the page.', ['All right', () => note('')])
  const use = page => () => { failed(live.digest, 'The person went back from it.'); change(page) }
  note('Use another page:', ['the one before', use(one)], ...[one.digest, live.digest].includes(builtIn.digest) ? [] : [['the one that is built in', use(builtIn)]], ['keep this one', () => note('')])
}
/** Takes a page out that says so much that nothing else gets through. */
function floods() {
  const before = another()
  live.close()
  failed(live.digest, 'It said too much in use.')
  note('This page was closed, as it said too much.')
  if (before) change(before)
}
function fails(error) {
  const before = another()
  console.error(error)
  if (live) failed(live.digest, error.message)
  if (before) note(`This page failed: ${error.message}`, ['Use the one before', () => change(before)])
}

/** The size of the letters, in pixels. 14.67 are the 11 points of a terminal. */
let size = Number(localStorage.getItem('size')) || 14.67
function sized(now) {
  size = Math.min(40, Math.max(8, now))
  try { localStorage.setItem('size', size) } catch (error) { console.error(error) }
  document.documentElement.style.fontSize = `${size}px`
  live?.ask('size', size).catch(() => {})
}
document.documentElement.style.fontSize = `${size}px`
// A broken version must not own the way back.
let prefix = false
addEventListener('keydown', event => {
  if (prefix && event.key === 'b' && !event.ctrlKey) goBack()
  prefix = event.ctrlKey && event.key === 'b'
})

// --- from the start to the end of the tab

const code = new URLSearchParams(location.hash.slice(1)).get('code')
// No server and no log sees a fragment, and no history keeps this one.
history.replaceState(null, '', location.pathname)
if (code) {
  const given = await post('enter', { code }).catch(() => null)
  if (given) for (const kept of [sessionStorage, localStorage]) try { kept.setItem('key', given.key) } catch (error) { console.error(error) }
}
const OVER = {
  older: 'Rig moved to a newer tab.',
  lost: 'This tab is not connected any more. Run `rig node open` to open Rig again.',
  stranger: 'Something else than Rig answers at this address. Nothing was sent to it. Run `rig node open`.',
}
for (let wait = 200; !moved;) {
  const why = await greet().catch(() => 'away')
  if (why === 'older') hear.moved()
  if (OVER[why]) { note(OVER[why]); break }
  if (why === null) { wait = 200; await listen().catch(() => {}) }
  token = null
  if (moved) break
  away()
  await sleep(wait)
  wait = Math.min(wait * 2, 3000)
}
if (moved) {
  note('Rig moved to a newer tab.')
  // What Rig never took is nowhere else. It is here to be copied, and goes to nobody.
  const left = document.getElementById('left')
  const before = JSON.parse(sessionStorage.getItem('left') ?? '{"did":[]}').did
  for (const { t, target, text } of [...before, ...stream.held.map(({ action }) => action)]) if (t === 'prompt' || t === 'draft' && text) left.append(Object.assign(document.createElement('p'), { textContent: `Not sent to ${names.get(target) ?? 'an agent'}: ${text}` }))
}
