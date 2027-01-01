// The page of the tab, which no agent edits. It proves itself to Rig and has Rig
// do the same, shows versions of the interface in frames that reach neither it
// nor the network, and passes JSON between them and Rig. It keeps what the person
// typed, and each message until Rig knows what came of it, so Rig can restart
// under it.
import { sleep, within } from './play.js'
import { rehearse } from './rehearse.js'
import { traces } from './traces.js'

const [START, ANSWER] = [5000, 3000]
const kept = (name, none) => { try { return JSON.parse(localStorage.getItem(name)) ?? none } catch { return none } }
const keep = (name, value) => localStorage.setItem(name, JSON.stringify(value))

/** What was typed and not sent, by agent. */
const drafts = kept('drafts', {})
/** Messages that Rig has not settled: { id, action }, in order. */
let unsettled = kept('unsettled', [])
/** The agent that is shown. */
let target = kept('target', null)

const bar = document.getElementById('bar')
/** Says something above the page, with a button if there is something to do. */
function note(text, label, act) {
  bar.replaceChildren(text)
  if (label) bar.append(Object.assign(document.createElement('button'), { textContent: label, onclick: act }))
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
const post = async (path, body, headers) => {
  const answer = await fetch(path, { method: 'POST', headers, body: JSON.stringify(body) })
  return answer.ok ? answer.json() : null
}

let token = null
let build = null
const queue = []
let sending = false
/** In order: a draft must not overtake the message that empties it. What is said while Rig is away is dropped, and told anew when it is back. */
async function say(...messages) {
  if (!token) return
  queue.push(...messages)
  if (sending) return
  sending = true
  try { while (queue.length && token) if (!await post('say', queue.splice(0), { 'x-rig-token': token })) token = null } catch { token = null } finally { queue.length = 0; sending = false }
}
const act = (action, id = crypto.randomUUID()) => say({ act: { id, action } })

/** Lets each side prove itself. Resolves to why not, or null. */
async function greet() {
  const key = localStorage.getItem('key')
  if (!key) return 'lost'
  const word = hex(crypto.getRandomValues(new Uint8Array(32)))
  const theirs = await post('hello', { word })
  if (!theirs) return 'lost'
  // First they, or a program that took this address would learn something.
  if (theirs.proof !== await proof(key, 'rig', word, theirs.other)) return 'stranger'
  const let_in = await post('prove', { word, other: theirs.other, proof: await proof(key, 'tab', word, theirs.other) })
  if (!let_in) return 'lost'
  token = let_in.token
  // Rig was updated. All that was typed is kept.
  if (build !== null && build !== let_in.build) { location.reload(); await new Promise(() => {}) }
  build = let_in.build
  return null
}

const hear = {
  tell({ messages }) { live?.tell(ours(messages)).catch(fails) },
  all({ messages }) {
    if (next) whole?.(ours(messages))
    else if (live) live.tell(ours(messages)).catch(fails)
    else trying = trying.then(first).catch(fails)
  },
  shipped(version) { shipped = version },
  offer(version) { offered = version; if (live) trying = trying.then(() => tries(version)).catch(fails) },
  moved() { moved = true },
}
let moved = false

/** What Rig says, with what the person typed here in place of what Rig knows of it. */
function ours(messages) {
  for (const message of messages) {
    if (message.t === 'settled') { unsettled = unsettled.filter(({ id }) => id !== message.id); keep('unsettled', unsettled) }
    if (message.t !== 'chat' || !message.target) continue
    target = message.target
    keep('target', target)
    const draft = drafts[target]
    if (draft !== undefined && draft !== message.draft) { message.draft = draft; act({ t: 'draft', target, text: draft }) }
  }
  return messages.filter(({ t }) => t !== 'settled')
}

/** What a page asks for goes to Rig, and what must not be lost stays here. */
function asked(action) {
  const id = crypto.randomUUID()
  if (action.t === 'draft') { drafts[action.target] = action.text; keep('drafts', drafts) }
  if (action.t === 'prompt') {
    drafts[action.target] = ''
    keep('drafts', drafts)
    unsettled.push({ id, action })
    keep('unsettled', unsettled)
    if (!token) away()
  }
  act(action, id)
}

/** Shows the messages that wait for Rig. */
function away() {
  const pending = unsettled.filter(({ action }) => action.target === target).map(({ action }) => ({ text: action.text, state: 'unknown', why: 'Rig is restarting' }))
  live?.tell([{ t: 'pending', pending }]).catch(fails)
}

async function listen() {
  const news = await fetch('news', { headers: { 'x-rig-token': token } })
  if (!news.ok) return
  note('')
  if (target) act({ t: 'show', target })
  say(...unsettled.map(({ id, action }) => ({ act: { id, action } })))
  const reader = news.body.pipeThrough(new TextDecoderStream()).getReader()
  let rest = ''
  for (let part; !(part = await reader.read()).done;) {
    const lines = (rest + part.value).split('\n')
    rest = lines.pop()
    for (const line of lines) { const message = JSON.parse(line); hear[message.t]?.(message) }
  }
}

// --- versions of the interface. Each has a frame of its own.

/** The one in use, the one that is to follow it, and what gives that one everything. */
let [live, next, whole] = [null, null, null]
/** What is built in, and what the person has in their own folder: { src, digest }. */
let [shipped, offered] = [null, null]
let trying = Promise.resolve()

/** Opens a version in a frame. On trial its keys are made up, and nobody sees it. */
async function open(src, trial) {
  const frame = Object.assign(document.createElement('iframe'), { title: 'Interface', src: trial ? `${src}?trial` : src })
  frame.setAttribute('sandbox', 'allow-scripts')
  const [said, faults, waits] = [[], [], new Map()]
  let [port, ready, count] = [null, false, 0]
  const page = {
    frame, said, src,
    fault() { if (faults.length) throw new Error(faults[0]) },
    call: message => within(ANSWER, new Promise((resolve, reject) => { waits.set(++count, { resolve, reject }); port.postMessage({ ...message, n: count }) }), 'The page did not answer'),
    ask: (what, value) => page.call({ t: 'ask', what, value }),
    tell: messages => page.call({ t: 'tell', messages }),
    count: word => page.ask('count', word),
    settle: () => page.ask('drawn'),
    async box() { return (await page.find()).text },
    async find() { return await page.ask('textBox') ?? Promise.reject(new Error('There is no text box')) },
    async press(words) { const at = await page.ask('control', words); if (!at) throw new Error(`Nothing is labelled ${words.join(' ')}`); await page.ask('click', at) },
    key: chord => page.ask('press', chord),
    async write(text) { await page.ask('click', (await page.find()).at); await page.ask('type', text) },
    async enter() { await page.ask('click', (await page.find()).at); await page.ask('press', 'Enter') },
    async close() { removeEventListener('message', greeted); frame.remove() },
  }
  const greeted = ({ source, data }) => {
    if (source !== frame.contentWindow || port || data !== 'rig') return
    const { port1, port2 } = new MessageChannel()
    port = port1
    port.onmessage = ({ data: { n, value, error, action, fault, ready: listens } }) => {
      if (listens) ready = true
      else if (fault) { faults.push(fault); if (page === live) fails(new Error(fault)) }
      else if (action) { if (trial) said.push(action); else if (page === live) asked(action) }
      else { const { resolve, reject } = waits.get(n) ?? {}; waits.delete(n); if (error === undefined) resolve?.(value); else reject?.(new Error(error)) }
    }
    source.postMessage('rig', '*', [port2]) // a sandboxed frame has no address to name
  }
  addEventListener('message', greeted)
  document.body.append(frame)
  try {
    for (const end = performance.now() + START; !ready; await sleep(5)) {
      page.fault()
      if (performance.now() > end) throw new Error(`It never called rig.listen (${START} ms)`)
    }
    return page
  } catch (error) { await page.close(); throw error }
}

/** Puts a version in the place of the one in use, once it has everything. */
async function change({ src, digest }) {
  const before = live
  next = await open(src, false)
  try {
    const all = new Promise(resolve => { whole = resolve })
    say('all')
    await next.tell(await within(ANSWER, all, 'Rig did not answer'))
    next.fault()
  } catch (error) { await next.close(); [next, whole] = [null, null]; throw error }
  ;[live, next, whole] = [next, null, null]
  live.digest = digest
  keep('accepted', digest)
  live.frame.className = 'shown'
  live.frame.focus()
  if (before) await before.close()
  say('all') // the state may have moved while it was told
}

/** What happens with a version that passed while another is in use. The one place where this is chosen: the person says when. */
const whenReady = version => note('A new version of this page is ready.', 'Change to it', () => { note(''); change(version).catch(fails) })

const verdict = async ({ src, digest }) => {
  const { why } = await rehearse(() => open(src, true), null, traces, Math.floor(Math.random() * 1e6))
  say({ tried: { digest, why } })
  return why
}
/** The last one that was tried, so that none is tried twice. */
let tried = null
async function tries(version) {
  if (version.digest === live?.digest || version.digest === tried) return
  tried = version.digest
  if (await verdict(version).catch(error => error.message) === null) whenReady(version)
}
/** The person's own if they changed to it before, else the one that is built in. */
async function first() {
  const own = offered
  if (own && own.digest === kept('accepted', null)) {
    try { return await change(own) } catch (error) { console.error(error) }
  }
  await change(shipped)
  if (own) await tries(own)
}
function fails(error) {
  if (!live || live.digest === shipped?.digest) return console.error(error)
  note(`This page failed: ${error.message}`, 'Use the one that is built in', () => { note(''); change(shipped).catch(console.error) })
}

// --- from the start to the end of the tab

const code = new URLSearchParams(location.hash.slice(1)).get('code')
// No server and no log sees a fragment, and no history keeps this one.
history.replaceState(null, '', location.pathname)
if (code) {
  const given = await post('enter', { code }).catch(() => null)
  if (given) localStorage.setItem('key', given.key)
}
const OVER = {
  lost: 'This tab is not connected any more. Run `rig node open` to open Rig again.',
  stranger: 'Something else than Rig answers at this address. Nothing was sent to it. Run `rig node open`.',
}
for (let wait = 200; !moved;) {
  const why = await greet().catch(() => 'away')
  if (OVER[why]) { note(OVER[why]); break }
  if (why === null) { wait = 200; await listen().catch(() => {}) }
  token = null
  if (moved) break
  note('Rig is restarting. You can go on typing.')
  away()
  await sleep(wait)
  wait = Math.min(wait * 2, 3000)
}
if (moved) note('Rig moved to a newer tab.')
