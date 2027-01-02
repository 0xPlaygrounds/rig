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
    shut()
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
  return [...messages, ...arrivals()]
}

/** What a page asks for. */
function asked(action) {
  // It opens the commands, and does none of them.
  if (action.t === 'commands') return offers(action.list)
  if (action.t === 'menu') { if (menu.hidden) commands(!!action.find); if (finds && action.text) { find.value += action.text; draw() } if (finds && ['Enter', 'Escape', 'ArrowUp', 'ArrowDown'].includes(action.key)) pressed({ key: action.key }); return }
  if (action.t === 'dismiss' && stream.takesBack(action.id)) return tellPending()
  stream.did(action, Date.now())
  if (['show', 'prompt', 'draft'].includes(action.t)) acts++
  if (action.t === 'show') { if (target !== action.target) before = target; [target, pending] = [action.target, []] }
  if (action.t === 'show' || action.t === 'prompt') tellPending()
  if (!token) away()
  deliver(action.t === 'draft' || action.t === 'place' ? 250 : 0)
}

/** What the page asks the node for, also while it is opened, and its answer. One that is lost on the way is asked again under the same id, so that nothing is done twice. */
async function calls({ n, target, request }, page) {
  const body = { id: crypto.randomUUID(), page: page.digest ?? '', target, request }
  const end = Date.now() + 15_000
  let answer = null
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
const inUse = { calls: (call, page) => calls(call, page), touched: page => { if (page === live) { aside = true; keys() } }, asked: (action, page) => { if (action.t === 'paint') return paints(action, page); if (action.t === 'commands') page.commands = action.list; if (page === live) asked(action) }, command: (key, page) => { if (page === live) command(key) }, then: (key, page) => { if (page !== live) return; if (held) held.push(key); else if (!menu.hidden) pressed({ key }) }, fails: (error, page) => { if (page === live) fails(error) }, floods: page => { if (page === live) floods() } }

// Who has the keys: the list of commands while it is open, else the form, else the page.
// This is the only place that gives them. Whatever opens, closes or takes them calls `keys`.
/** Whether the person went from the open form into the page, and writes there. */
let aside = false
/** What is typed while a command of the page opens its field, until the field has it. */
let held = null
function keys() {
  if (held) return
  const has = document.activeElement
  const over = !menu.hidden ? menu : !launch.hidden && !aside ? launch : null
  // What Rig says has buttons, and one that was reached with Tab keeps them.
  if (over ? over.contains(has) : has === live?.frame || !bar.hidden && bar.contains(has)) return
  if (over) return (over === folder.form ? folder : finds ? find : menu).focus()
  if (!live) return
  // The frame alone is not enough: what had the keys in the page has lost them, and only the
  // page can give them back. Firefox also forgets a focus that is set while what had it goes.
  live.frame.focus()
  live.ask('keys').catch(() => {})
}
// A page can take the focus at any time, and no browser keeps it from that, not even with `inert`.
document.addEventListener('focusout', () => setTimeout(keys))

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
    offers(live.commands)
    live.frame.className = 'shown'
    keys()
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
  if (!one) return brief('There is no other version of the page.')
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

// --- sessions. Only the person begins and ends them, so no version of the page can ask for it.

const [launch, machine, folder, model, result, menu, find, list, whyNot] = ['launch', 'machine', 'folder', 'model', 'result', 'commands', 'find', 'list', 'why'].map(id => document.getElementById(id))
/** Asks Rig for something of a session. It says what it `made`, why it `failed`, or that it is `unknown`. */
async function wants(what) {
  if (!token) return { failed: 'Rig is away. Try again once it is back.' }
  return await post('session', what, { 'x-rig-token': token }).catch(() => null) ?? { unknown: true }
}
const inSight = () => agents.find(agent => agent.target === target && agent.group)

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
function turnTo(target) { keys(); return [{ t: 'turn', target }] }

function show(shown) {
  if (shown && launch.hidden) aside = false
  launch.hidden = !shown
  keys()
}
launch.addEventListener('focusin', () => { aside = false })
function opens() {
  show(true)
  choices()
}
launch.onkeydown = event => { if (event.key === 'Escape') show(false) }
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
/** Ends a whole session, and always asks first: all its agents go, also those out of sight. */
async function ends(agent, sure) {
  if (!agent) return
  const { target, group, session: name } = agent
  const since = acts
  const answer = await wants({ end: { target, id: crypto.randomUUID(), sure } })
  if ('asks' in answer) {
    const { agents: all = 0, work = 0 } = answer.asks ?? {}
    const has = answer.asks ? `${all === 1 ? 'Its one agent' : `All ${all} agents of it`} will stop${work ? `, and ${work === 1 ? 'one' : work} still ${work === 1 ? 'works' : 'work'}` : ''}.` : 'It does not say whether something works in it.'
    return note(`End the session ${name}? ${has} What was said stays saved.`, ['End the session', () => { note(''); ends(agent, true) }], ['Keep it', () => { note(''); keys() }])
  }
  if (answer.failed) return note(`${name} was not ended. ${answer.failed}`)
  note(answer.unknown ? `It is not known whether ${name} ends. If it does, it goes from the list.` : `${name} is ending.`)
  ending = { group, name, since }
  tell(arrivals())
}
/** Closes the agent in sight, by the rule of `/agent close`: not while it works or asks, and not the last one. Its session goes on. */
async function closes(agent) {
  if (!agent) return
  // As in the terminal: the one to its right is next, else the one to its left, and one of its session before others.
  const all = listed()
  const at = all.findIndex(({ target }) => target === agent.target)
  const near = [...all.slice(at + 1), ...all.slice(0, at).reverse()]
  const next = near.find(({ group }) => group === agent.group) ?? near[0]
  const answer = await wants({ close: { target: agent.target, id: crypto.randomUUID() } })
  if (answer.failed) return note(`${agent.name} was not closed. ${answer.failed}`, ['All right', () => { note(''); keys() }])
  if (!answer.unknown && target === agent.target) go(next)
  brief(answer.unknown ? `It is not known whether ${agent.name} was closed. If it was, it goes from the list.` : `${agent.name} was closed. What was said stays saved.`)
}
async function begins(agent, sure) {
  if (!agent) return
  const since = acts
  const answer = await wants({ fresh: { target: agent.target, id: crypto.randomUUID(), sure } })
  if (answer.busy) return note(`${agent.name} is still working. It goes on beside the new agent.`, ['Start a new agent', () => { note(''); begins(agent, true) }], ['Leave it', () => note('')])
  if (!answer.made) return note(answer.failed ? `No new agent. ${answer.failed}` : 'It is not known whether there is a new agent. If there is, it comes into the list.')
  made = { target: answer.made, since }
  tell(arrivals())
}

// --- the commands, with the keys of the terminal. They are here, and not in the page, as some of them begin and end things, and as a page that is no good must not be able to hide them.

/** Who was in sight before. */
let before = null
const listed = () => agents.filter(({ number }) => number)
const go = agent => { if (agent) tell(turnTo(agent.target)) }
function step(by) { const all = listed(); go(all[(all.findIndex(agent => agent.target === target) + by + all.length) % all.length]) }
const needs = () => { const others = listed().filter(agent => agent.target !== target); return others.find(({ state }) => state === 'Waiting') ?? others.find(({ unseen }) => unseen) }
/** The size of the letters, in pixels. 14.67 are the 11 points of a terminal. */
let size = Number(localStorage.getItem('size')) || 14.67
function sized(now) {
  size = Math.min(40, Math.max(8, now))
  try { localStorage.setItem('size', size) } catch (error) { console.error(error) }
  document.documentElement.style.fontSize = `${size}px`
  live?.ask('size', size).catch(() => {})
}
document.documentElement.style.fontSize = `${size}px`
/** By group: the key, what it does, how, and why it cannot be done now. */
const COMMANDS = [
  ['Sessions', [
    ['[', 'previous', () => step(-1), () => listed().length < 2 && 'There is only one.'],
    [']', 'next', () => step(1), () => listed().length < 2 && 'There is only one.'],
    ['1-9', 'by its number', () => {}, () => 'Press the number itself. Ctrl and the number does it at once.'],
    ['a', 'next that needs you', () => go(needs()), () => !needs() && 'Nobody needs you now.'],
    ['Backspace', 'last shown', () => go(agents.find(agent => agent.target === before)), () => !agents.some(agent => agent.target === before) && 'There was none before.'],
    ['n', 'new session', opens],
    ['t', 'new agent in this session', () => begins(inSight(), false), () => !inSight() && 'No session is in sight.'],
    ['x', 'close this agent', () => closes(inSight()), () => !inSight() && 'No session is in sight.'],
    ['E', 'end the whole session', () => ends(inSight(), false), () => !inSight() && 'No session is in sight.'],
  ]],
  ['Foxes', [
    ['f', 'foxes', () => tell([{ t: 'foxes' }]), () => !live && 'No page is in use.'],
    ['v', 'talk to this one', () => asked({ t: 'companion', target }), () => !inSight() && 'No session is in sight.'],
  ]],
  ['This window', [
    ['+', 'larger letters', () => sized(size * 1.1)],
    ['-', 'smaller letters', () => sized(size / 1.1)],
    ['0', 'letters as in the terminal', () => sized(14.67)],
    ['b', 'back to another page', goBack, () => !another() && 'No agent has changed the page.'],
  ]],
]
const own = COMMANDS.flatMap(([, them]) => them)
/** Keys that the page may have for a better command of its own. Nobody can take those that end, close or lead back. */
const LENT = ['t']
let all = own
/** The commands of the page in use, among those of Rig. It can add to them, and take none away. */
let theirs = []
function offers(list) {
  if (!Array.isArray(list)) return
  theirs = list.slice(0, 200).filter(one => typeof one?.name === 'string' && one.name.length < 80).map(({ key, name, group }) => ({ group: typeof group === 'string' ? group.slice(0, 40) : 'This page', one: [typeof key === 'string' && (LENT.includes(key) || !own.some(([its]) => its === key)) ? key.slice(0, 12) : '', name, () => hands(name), null, true] }))
  const taken = theirs.map(({ one: [key] }) => key).filter(key => LENT.includes(key))
  all = [...own.filter(([key]) => !taken.includes(key)), ...theirs.map(({ one }) => one)]
  if (!menu.hidden) draw()
}
/** By group, those of Rig first. */
const groups = () => {
  const found = COMMANDS.map(([group, them]) => [group, them.filter(one => all.includes(one))])
  for (const { group, one } of theirs) { const its = found.find(([name]) => name === group); if (its) its[1].push(one); else found.push([group, [one]]) }
  return found
}
let chosen = 0
let finds = false
const found = () => all.filter(([key, name]) => !finds || find.value.trim().toLowerCase().split(/\s+/).every(word => name.includes(word) || key.toLowerCase() === word))
function draw() {
  const these = found()
  chosen = Math.min(Math.max(chosen, 0), these.length - 1)
  list.replaceChildren(...groups().flatMap(([group, them]) => {
    const here = them.filter(one => these.includes(one))
    return here.length ? [Object.assign(document.createElement('b'), { textContent: group }), ...here.map(one => {
      const [key, name, , why] = one
      const row = document.createElement('div')
      row.append(Object.assign(document.createElement('kbd'), { textContent: key }), name)
      for (const [attribute, value] of Object.entries({ role: 'option', 'aria-selected': these[chosen] === one, 'aria-disabled': !!why?.() })) row.setAttribute(attribute, value)
      row.onclick = () => run(one)
      return row
    })] : []
  }))
  list.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest' })
  whyNot.textContent = these.length ? these[chosen][3]?.() || '' : 'No command has these words.'
}
/** Opens the list. With `named` one finds a command by its words, else by its key. */
function commands(named) {
  if (moved) return
  ;[finds, chosen, find.value, find.hidden] = [named, 0, '', !named]
  menu.hidden = false
  menu.tabIndex = -1
  draw()
  keys()
}
function shut() {
  if (menu.hidden) return
  menu.hidden = true
  keys()
}
/** What is typed while a command of the page opens its field, for that field. */
async function hands(name) {
  const page = live
  if (!page) return
  const mine = held = []
  // Nobody takes the focus meanwhile, or the page would forget to which field it gave it.
  menu.hidden = true
  await page.tell([{ t: 'command', name }]).catch(() => {})
  // Somebody opened the list again meanwhile.
  if (held !== mine) return
  page.frame.focus()
  do await page.ask('keys', mine.splice(0)).catch(() => {}); while (held === mine && mine.length)
  if (held !== mine) return
  held = null
  keys()
}
addEventListener('keydown', event => {
  if (!held || event.isComposing || ['Control', 'Shift', 'Alt', 'Meta'].includes(event.key)) return
  if (event.ctrlKey || event.altKey || event.metaKey) { held = null; return }
  event.preventDefault()
  event.stopImmediatePropagation()
  held.push(event.key)
}, true)
function run(one) {
  const why = one[3]?.()
  if (why) { chosen = found().indexOf(one); draw(); return }
  if (one[4]) return one[2]()
  shut()
  one[2]()
}
find.oninput = () => { chosen = 0; draw() }
menu.onkeydown = event => { if (!event.isComposing && pressed(event)) event.preventDefault() }
/** Does what `key` means while the list is open. Whether it means anything. */
function pressed({ key, ctrlKey = false, altKey = false, metaKey = false }) {
  const moves = { ArrowUp: -1, ArrowDown: 1, PageUp: -8, PageDown: 8 }[key]
  if (key === 'Escape') shut()
  else if (key === 'Enter') { const one = found()[chosen]; if (one) run(one) }
  else if (moves) { chosen += moves; draw() }
  else if (ctrlKey && key === 'b') shut()
  else if (finds || ctrlKey || altKey || metaKey) return false
  else if (/^[1-9]$/.test(key)) { shut(); go(listed().find(({ number }) => number === Number(key))) }
  else { const one = all.find(one => one[0] === (key === '=' ? '+' : key)); if (one) run(one); else return false }
  return true
}
addEventListener('pointerdown', event => { if (!menu.hidden && !menu.contains(event.target)) shut() })
/** A key that the window keeps for Rig, pressed in the page or here. */
function command(key) {
  held = null
  if (key === 'b') return menu.hidden ? commands(false) : shut()
  if (key === 'F9') return closes(inSight())
  if (/^[1-9]$/.test(key)) return go(listed().find(({ number }) => number === Number(key)))
  if (key === '0') return sized(14.67)
  sized(key === '-' ? size / 1.1 : size * 1.1)
}
addEventListener('keydown', event => {
  const key = event.key === '=' ? '+' : event.key
  if (!event.isTrusted || !menu.hidden || event.altKey || event.metaKey || !(event.ctrlKey ? /^[b0-9+-]$/ : /^F9$/).test(key)) return
  event.preventDefault()
  command(key)
}, true)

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
