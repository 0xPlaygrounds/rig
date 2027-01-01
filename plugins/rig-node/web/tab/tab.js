// The page of the tab, which no agent edits. It proves itself to Rig and has Rig
// do the same, shows versions of the interface in frames that reach neither it
// nor the network, and passes JSON between them and Rig. It keeps what the person
// typed, and each message until Rig knows what came of it, so Rig can restart
// under it.
import { open } from './page.js'
import { rehearse, sleep } from './play.js'
import { trial } from './trial.js'

const kept = (name, none) => { try { return JSON.parse(localStorage.getItem(name)) ?? none } catch { return none } }
/** Keeps it over a reload. Where there is no room it is still in use here, and said to Rig. What was kept before goes even so: it would come back as if it were new. */
function keep(name, value) {
  for (const last of [false, true]) try { return localStorage.setItem(name, JSON.stringify(value)) } catch (error) { if (last) console.error(error); localStorage.removeItem(name) }
}
/** Half of a pair of letters is none, and nobody but JavaScript can read it. */
const clean = said => Object.fromEntries(Object.entries(said).map(([name, value]) => [name, typeof value === 'string' ? value.toWellFormed() : value]))

/** What was typed and not sent, by agent. */
const drafts = clean(kept('drafts', {}))
/** What was typed to an agent before the page had the draft there was. It goes behind that one. */
const begun = clean(kept('begun', {}))
/** The page that has all of `begun` in sight still, and puts it there itself. */
let begunIn = null
/** Messages that Rig has not settled: { id, action, said }, in order. `said`: Rig may have it. */
let unsettled = kept('unsettled', []).map(one => ({ ...one, action: clean(one.action) }))
/** Messages that Rig never took, until the person dismisses them: { id, target, text, why }. */
let refused = kept('refused', [])
/** The agent that is shown. */
let target = kept('target', null)

const bar = document.getElementById('bar')
/** Says something above the page, with a button for each thing one can do: [what it says, what it does]. */
function note(text, ...acts) {
  bar.replaceChildren(text, ...acts.map(([textContent, onclick]) => Object.assign(document.createElement('button'), { textContent, onclick })))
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

let token = null
let build = null
/** Ends the line on which Rig tells what is new. */
let line = null
const queue = []
let sending = false
/** More letters than this are not said at once. Rig takes less, and a request of too much would fail for ever. */
const MOST = 300_000
/** In order: a draft must not overtake the message that empties it. What is said while Rig is away is dropped, and told anew when it is back. */
async function say(...messages) {
  if (!token) return
  queue.push(...messages)
  if (sending) return
  sending = true
  try { while (queue.length && token) await give(queue.splice(0, 2)) } catch { token = null }
  ;[queue.length, sending] = [0, false]
  // Without the key to speak there is no use in listening. What may still come is that another tab is in use.
  if (!token) setTimeout(line => line?.abort(), 500, line)
}
/** Gives Rig some messages. One that it cannot read is refused, and holds up no other. */
async function give(messages) {
  const answer = await ask('say', messages, { 'x-rig-token': token })
  if (answer.ok) return refuse((await answer.json()).refused ?? [])
  if (answer.status === 403) token = null
  else if (messages.length > 1) for (const one of messages) { if (token) await give([one]) }
  else refuse([messages[0].act?.id])
}
const act = (action, id = crypto.randomUUID()) => say({ act: { id, action } })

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
  // Rig was updated. All that was typed is kept.
  if (build !== null && build !== let_in.build) { location.reload(); await new Promise(() => {}) }
  build = let_in.build
  return null
}

const hear = {
  tell({ messages }) { tell(ours(messages)) },
  all({ messages }) {
    if (live) tell(ours(messages))
    else trying = first(ours(messages)).catch(error => note(`No page works: ${error.message}`))
  },
  pages({ list }) { [pages, tried, offered] = [list, null, null] },
  offer(version) { offered = version.src; trying = trying.then(() => tries(version)) },
  moved() {
    moved = true
    // It must neither send nor keep anything any more.
    live?.close()
    live = null
  },
}
let moved = false

/** Tells the page in use. One that says nothing is asked once more, as the machine may just have been asleep. */
async function tell(messages) {
  const page = live
  if (!page) return
  try { await page.tell(messages) } catch (error) {
    if (error.silent && await page.ask('alive').catch(() => false)) return
    if (page === live) fails(error)
  }
}

/** What Rig says, with what the person typed here in place of what Rig knows of it. */
function ours(messages) {
  for (const message of messages) {
    if (message.t === 'settled') { unsettled = unsettled.filter(({ id }) => id !== message.id); keep('unsettled', unsettled) }
    if (message.t === 'pending' && message.target === target) message.pending = waiting(message.pending)
    if (message.t !== 'chat' || !message.target) continue
    if (target === null) { target = message.target; keep('target', target) }
    if (message.target === target) message.pending = waiting(message.pending)
    const whose = message.target
    let draft = drafts[whose] ?? message.draft
    if (begun[whose] !== undefined && !(live && begunIn === live)) {
      draft = [draft, begun[whose]].filter(Boolean).join('\n')
      delete begun[whose]
      keep('begun', begun)
      drafts[whose] = draft
      keep('drafts', drafts)
    }
    if (draft !== message.draft) { message.draft = draft; if (draft.length <= MOST) act({ t: 'draft', target: whose, text: draft }) }
  }
  // Rig that began anew shows nobody until it is asked to.
  return messages.filter(({ t, target: whose }) => t !== 'settled' && !(t === 'chat' && whose === null && target !== null))
}

/** What Rig said last of the messages on their way to the agent in sight. */
let pending = []
/** The same, and those that Rig never took. */
function waiting(now) {
  pending = now
  return [...pending, ...refused.filter(one => one.target === target).map(({ id, text, why }) => ({ id, text, state: 'refused', why }))]
}
const tellPending = () => tell([{ t: 'pending', target, pending: waiting(pending) }])
/** Keeps a message in sight that Rig does not take. */
function refuse(ids, why = 'not sent, as it cannot be read') {
  const these = unsettled.filter(({ id }) => ids.includes(id))
  if (!these.length) return
  unsettled = unsettled.filter(({ id }) => !ids.includes(id))
  keep('unsettled', unsettled)
  refused.push(...these.map(({ id, action }) => ({ id, target: action.target, text: String(action.text), why })))
  keep('refused', refused)
  tellPending()
}

/** What a page asks for goes to Rig, and what must not be lost stays here. */
function asked(said) {
  const action = clean(said)
  const id = crypto.randomUUID()
  if (action.t === 'show') { target = action.target; keep('target', target); pending = [] }
  if (action.t === 'dismiss' && refused.some(one => one.id === action.id)) {
    refused = refused.filter(one => one.id !== action.id)
    keep('refused', refused)
    return tellPending()
  }
  if (action.t === 'draft' && action.joins) {
    begun[action.target] = action.text
    begunIn = live
    return keep('begun', begun)
  }
  if (action.t === 'draft' || action.t === 'prompt') {
    if (begun[action.target] !== undefined) { delete begun[action.target]; keep('begun', begun) }
    // A message ends the draft that it was, and no other.
    if (action.t === 'draft') drafts[action.target] = action.text
    else if (drafts[action.target] === action.text) drafts[action.target] = ''
    keep('drafts', drafts)
  }
  const long = action.text?.length > MOST
  if (action.t === 'prompt') {
    unsettled.push({ id, action, said: token !== null && !long })
    keep('unsettled', unsettled)
    if (long) refuse([id], 'not sent, as it is too long')
    else if (!token) away()
  }
  if (!long) act(action, id)
}

/** Shows the messages that wait for Rig. */
function away() {
  pending = unsettled.filter(({ action }) => action.target === target).map(({ action }) => ({ text: action.text, state: 'unknown', why: 'Rig is restarting' }))
  tellPending()
}

async function listen() {
  line = new AbortController()
  const news = await fetch('news', { headers: { 'x-rig-token': token }, signal: line.signal })
  if (!news.ok) return
  note('')
  if (target) act({ t: 'show', target })
  say(...unsettled.map(({ id, action, said }) => ({ act: { id, action: said ? { ...action, again: true } : action } })))
  for (const one of unsettled) one.said = true
  keep('unsettled', unsettled)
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
const inUse = { asked: (action, page) => { if (page === live) asked(action) }, fails: (error, page) => { if (page === live) fails(error) }, floods: page => { if (page === live) floods() } }

/** Opens what was in use last, or the next one that works. */
async function first(messages) {
  let problem = new Error('there is none')
  for (const page of pages) {
    let opened
    try {
      opened = await open(page.src, inUse)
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
    live.frame.className = 'shown'
    live.frame.focus()
    back.hidden = !another()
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
  // Not until all is said that the page asks for: it may never end. What the person wrote is kept here.
  for (const end = performance.now() + 5000; !token && performance.now() < end;) await sleep(50)
  const answer = token && await post('say', [{ use: version.digest }], { 'x-rig-token': token }).catch(() => null)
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
const back = document.getElementById('back')
back.onclick = () => {
  const [before, builtIn] = [another(), pages.at(-1)]
  const use = page => () => { failed(live.digest, 'The person went back from it.'); change(page) }
  note('Use another page:', ['the one before', use(before)], ...[before.digest, live.digest].includes(builtIn.digest) ? [] : [['the one that is built in', use(builtIn)]], ['keep this one', () => note('')])
}
/** Takes a page out that says so much that nothing else gets through. */
function floods() {
  const before = another()
  live.close()
  // What it said goes no further. What the person typed is kept here, and told anew.
  queue.length = 0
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
  note('Rig is restarting. You can go on typing.')
  away()
  await sleep(wait)
  wait = Math.min(wait * 2, 3000)
}
if (moved) note('Rig moved to a newer tab.')
