// The page of the tab, which no agent edits. It proves itself to Rig and has Rig
// do the same, shows versions of the interface in frames that reach neither it
// nor the network, and passes JSON between them and Rig. What the person did is
// Rig's to keep. Until Rig has it, it is here in `stream`, and nowhere else.
import { open } from './page.js'
import { rehearse, sleep } from './play.js'
import { Stream } from './stream.js'
import { trial } from './trial.js'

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
const say = async (...messages) => token && await post('say', messages, { 'x-rig-token': token }).catch(() => null)

let token = null
let build = null
/** Ends the line on which Rig tells what is new. */
let line = null
const stream = new Stream(hex(crypto.getRandomValues(new Uint8Array(16))))
let under = false
let soon = null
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
  else if (stream.held.length) deliver(250)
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

const hear = {
  machines({ peers }) {
    const before = machine.options.length ? machine.value : 'local'
    machine.replaceChildren(new Option('This machine', 'local'), ...peers.map(([id, name]) => new Option(name, id)))
    // Removing the selected peer must never turn a remote start into a local one.
    machine.value = before
  },
  tell({ messages }) { tell(withHeld(messages)) },
  all({ messages }) {
    if (live) tell(withHeld(messages))
    else trying = first(withHeld(messages)).catch(error => note(`No page works: ${error.message}`))
  },
  pages({ list }) { [pages, tried, offered] = [list, null, null] },
  offer(version) { offered = version.src; trying = trying.then(() => tries(version)) },
  moved() {
    moved = true
    top.hidden = true
    // It sends nothing any more.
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
/** All agents that Rig told of last, and how often the person did something in the page. */
let [agents, acts] = [[], 0]
let nodes = []
/** The same, and those that Rig has not taken. */
function waiting() {
  const why = token ? null : 'Rig is away, and this is not saved yet'
  const held = stream.messages(target).filter(({ id }) => pending.every(one => one.id !== id))
  return [...pending, ...held.map(one => ({ ...one, state: token ? 'sending' : 'waits', why, sends: false }))]
}
const tellPending = () => { if (target !== null) tell([{ t: 'pending', target, pending: waiting() }]) }
function withHeld(messages) {
  for (const message of messages) {
    if (message.t === 'world') { ({ agents, nodes } = message); for (const { target, name } of agents) names.set(target, name) }
    if (message.t === 'chat') target ??= message.target
    if ((message.t === 'chat' || message.t === 'pending') && message.target === target) { ({ pending } = message); message.pending = waiting() }
  }
  strip()
  return [...messages, ...arrivals()]
}

/** What a page asks for. */
function asked(action) {
  if (action.t === 'dismiss' && stream.takesBack(action.id)) return tellPending()
  stream.did(action, Date.now())
  if (['show', 'prompt', 'draft'].includes(action.t)) acts++
  if (action.t === 'show') { [target, pending] = [action.target, []]; strip() }
  if (action.t === 'show' || action.t === 'prompt') tellPending()
  if (!token) away()
  deliver(action.t === 'draft' || action.t === 'place' ? 250 : 0)
}

/** Says what becomes of what the person does now. */
function away() {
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

// --- sessions. Only the person begins and ends them, so no version of the page can ask for it.

const [top, here, fresh, end, opens, launch, machine, folder, model, result] = ['top', 'here', 'fresh', 'end', 'new', 'launch', 'machine', 'folder', 'model', 'result'].map(id => document.getElementById(id))
/** Asks Rig for something of a session. It says what it `made`, why it `failed`, or that it is `unknown`. */
async function wants(what) {
  if (!token) return { failed: 'Rig is away. Try again once it is back.' }
  return await post('session', what, { 'x-rig-token': token }).catch(() => null) ?? { unknown: true }
}
const inSight = () => agents.find(agent => agent.target === target && agent.group)
function strip() {
  const agent = inSight()
  here.textContent = here.title = agent ? `${nodes.length > 1 ? `${agent.node} / ` : ''}${agent.session}` : ''
  fresh.hidden = end.hidden = !agent
}

/** An agent that was made, to be shown once it is in the list, and a session that is to end. Each with what the person had done until then. */
let [made, ending] = [null, null]
/** What there is to tell the page of them now. Somebody who did something in the page meanwhile is not taken away from it. */
function arrivals() {
  if (ending && !agents.some(({ group }) => group === ending.group)) {
    const { name, since } = ending
    ending = null
    brief(`${name} has ended.`)
    const other = agents.find(({ group }) => group)
    if (other && since === acts && !inSight()) return turnTo(other.target)
  }
  const agent = made && agents.find(({ target, group }) => group && target === made.target)
  if (!agent) return []
  const { since } = made
  made = null
  if (since === acts) return turnTo(agent.target)
  note(`${agent.name} is ready.`, ['Show it', () => { note(''); tell(turnTo(agent.target)) }])
  return []
}
function turnTo(target) { live?.frame.focus(); return [{ t: 'turn', target }] }

function show(shown) {
  launch.hidden = !shown
  opens.setAttribute('aria-expanded', shown)
}
opens.onclick = () => {
  show(launch.hidden)
  if (launch.hidden) return
  choices()
  folder.focus()
}
/** Fills in the models of the machine, the usual one first and chosen. */
async function choices() {
  const node = machine.value
  model.replaceChildren(new Option('the usual one', ''))
  const { model: usual, models = [], folder: where, failed } = await wants({ choices: { node } })
  if (node !== machine.value) return
  if (failed) result.value = failed
  model.replaceChildren(new Option(usual ?? 'the usual one', ''), ...models.map(name => new Option(name)))
  folder.title = where ? `A whole path, one from ~, or one from ${where}` : ''
}
machine.onchange = () => { result.value = ''; choices() }
launch.onsubmit = async event => {
  event.preventDefault()
  const button = launch.querySelector('button')
  const [node, id, since] = [machine.value, crypto.randomUUID(), acts]
  button.disabled = true
  result.value = 'Starting. The first time on a machine this takes some minutes.'
  let answer = await wants({ start: { node, id, folder: folder.value.trim(), model: model.value || null } })
  while (!answer.made && !answer.failed && !moved) {
    await sleep(500)
    if (token) answer = await wants({ started: { node, id } })
  }
  button.disabled = false
  result.value = answer.failed ? `Not started. ${answer.failed}` : ''
  show(!!answer.failed)
  if (!answer.made) return
  folder.value = ''
  made = { target: answer.made, since }
  tell(arrivals())
}

/** Says something that needs no answer, for a while. */
function brief(text) { note(text); setTimeout(() => { if (bar.textContent === text) note('') }, 6000) }
end.onclick = () => ends(inSight(), false)
/** Unless the person is `sure`, Rig does nothing while something works, and says so. */
async function ends(agent, sure) {
  if (!agent) return
  const { target, group, session: name } = agent
  const since = acts
  const answer = await wants({ end: { target, id: crypto.randomUUID(), sure } })
  if (answer.busy) return note(`${name} is still working. Ending it stops that.`, ['End it', () => { note(''); ends(agent, true) }], ['Leave it', () => note('')])
  if (answer.failed) return note(`${name} was not ended. ${answer.failed}`)
  note(answer.unknown ? `It is not known whether ${name} ends. If it does, it goes from the list.` : `${name} is ending.`)
  ending = { group, name, since }
  tell(arrivals())
}
fresh.onclick = () => begins(inSight(), false)
async function begins(agent, sure) {
  if (!agent) return
  const since = acts
  const answer = await wants({ fresh: { target: agent.target, id: crypto.randomUUID(), sure } })
  if (answer.busy) return note(`${agent.name} is still working. It goes on beside the new agent.`, ['Start a new agent', () => { note(''); begins(agent, true) }], ['Leave it', () => note('')])
  if (!answer.made) return note(answer.failed ? `No new agent. ${answer.failed}` : 'It is not known whether there is a new agent. If there is, it comes into the list.')
  made = { target: answer.made, since }
  tell(arrivals())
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
