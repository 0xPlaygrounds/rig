// The editable client. Rig tells it what to show and it may ask for ten things:
// prompt, show, stop, draft, place, older, whole, companion, dismiss, again. All
// that the person did is told to Rig at once, and a replacement is told everything
// again. ../README.md lists the messages.
import { boxes } from './boxes.js'
import { LOOK, cutName, embroider, seedOf, stream } from './cloth.js'
import { foxes } from './foxes.js'
import { INK, fox as foxOn, kitOf } from './ink.js'
import { called, lined, render } from './markdown.js'

const $ = id => document.getElementById(id)
const log = $('log')
const long = (className, text) => { const node = row(className, ''); node.append(...lined(text)); return node }
const row = (className, textContent) => Object.assign(document.createElement('div'), { className, textContent })

let agents = []
let target = null
/** Whom the fox and the voice speak with. */
let fox = null

// --- conversations. One that was drawn stays, hidden, so that going back to it
// draws only what is new. style.css leaves out of the layout what is far away.

const KEPT = 24
/** By target, the one looked at longest ago first. */
const views = new Map()
let view = null

/** By the kind of a row, as rig-nodes has them. A kind that is not here is drawn as a notice. */
const draw = {
  user: ({ text }) => long('user', text),
  agent({ text }) { const node = row('answer', ''); render(node, text); return node },
  notice: ({ text }) => long('thought', text),
  /** One line and a little of its output, until it is opened. All of it is there to be found. */
  tool({ text, call: { tool, arguments: args, status } }) {
    const node = row(`tool ${status}`, '')
    // No <button>, as what is in one cannot be selected.
    const head = row('head', `${ENDED[status] ?? 'how it ended was not understood:'} ${called(tool, args)}`.trim())
    const toggle = () => head.setAttribute('aria-expanded', node.classList.toggle('open'))
    for (const [attribute, value] of Object.entries({ role: 'button', tabindex: 0, 'aria-expanded': false })) head.setAttribute(attribute, value)
    head.onclick = () => { if (getSelection().isCollapsed) toggle() }
    head.onkeydown = event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); toggle() } }
    node.append(head, long('output', text))
    return node
  },
}
Object.assign(draw, { waiting: draw.user, kept: draw.user, report: draw.user, summary: draw.notice })
/** What is said above a row, if anything. */
const above = ({ kind, by }) => [by, { waiting: 'waiting', kept: 'goes with your next message', summary: 'summary of the above' }[kind]].filter(Boolean).join(', ')
const ENDED = { waiting: 'has not started:', running: 'running:', done: '', failed: 'failed:', refused: 'refused, did not run:', uncertain: 'not known whether this happened:' }

/** A message that is not in the conversation, and what the person can do with it. */
function waits({ id, text, state, why, sends }) {
  const node = row('', `${state}${why ? ` (${why})` : ''}: ${text}`)
  const whose = target
  const offer = (textContent, t) => node.append(' ', Object.assign(document.createElement('button'), { type: 'button', textContent, onclick: () => rig.send({ t, target: whose, id }) }))
  if (sends) offer(state === 'unknown' ? 'Send again' : 'Send', 'again')
  if (id && state !== 'sending') offer('Dismiss', 'dismiss')
  return node
}

function fresh() {
  const node = row('chat', '')
  log.append(node)
  sizes.observe(node)
  /** `first` is how many rows there are above those that are here. */
  return { node, seen: [], first: 0, asked: false }
}

const rowOf = told => {
  const node = (draw[told.kind] ?? draw.notice)(told)
  node.dataset.id = told.id
  if (above(told)) node.prepend(row('by', above(told)))
  if (told.cut) node.append(wholeOf(told))
  return node
}
const rowIn = (its, id) => its.node.querySelector(`:scope > [data-id="${CSS.escape(id)}"]`)

/** Puts `rows` in place of all from `at` on. */
function put(at, rows) {
  const { node, seen } = view
  while (node.childNodes.length > at) node.lastChild.remove()
  seen.splice(at, seen.length, ...rows.map(told => JSON.stringify(told)))
  node.append(...rows.map(rowOf))
}

/** Asks for the rows above, once at a time. */
function more() {
  if (!view?.first || view.asked) return
  view.asked = true
  rig.send({ t: 'older', target })
  offerOlder()
}
function offerOlder() {
  older.hidden = !view?.first
  older.textContent = view?.asked ? 'Fetching older messages' : `${view?.first} older messages`
}
const older = Object.assign(document.createElement('button'), { type: 'button', id: 'older', hidden: true, onclick: more })
log.append(older)

/** What a row that was shortened offers. The rest may be long, so it is fetched only if it is wanted. */
function wholeOf({ id }) {
  const button = Object.assign(document.createElement('button'), { type: 'button', className: 'whole', textContent: 'Shortened. Show all of it' })
  button.onclick = () => {
    button.textContent = 'Fetching all of it'
    rig.send({ t: 'whole', target, id })
  }
  return button
}

/** Shows what is here of the conversation `whose`. */
function lookAt(whose) {
  if (view) view.node.hidden = true
  view = views.get(whose) ?? fresh()
  views.delete(whose)
  views.set(whose, view)
  view.node.hidden = false
  if (views.size > KEPT) {
    const [oldest, { node }] = views.entries().next().value
    sizes.unobserve(node)
    node.remove()
    views.delete(oldest)
  }
  offerOlder()
}

/** Shows the conversation of `chat`, and draws what is not as it was. */
function turnTo({ target, rows, first }) {
  lookAt(target)
  let same = 0
  while (same < rows.length && view.seen[same] === JSON.stringify(rows[same])) same++
  put(same, rows.slice(same))
  Object.assign(view, { first, asked: false })
  offerOlder()
}

// --- where the person reads. Heights of what is far away are a guess until it
// is near, so the place is kept as a row and an offset and not as a number. The
// row goes by its name, as older ones can come above it.

/** '' is the end, and stays there as the chat grows. Else `row offset`. */
let place = ''
/** How often older rows were fetched to find the place. */
let sought = 0
/** Where go() left the log: elsewhere, somebody scrolled. */
let top = 0
let later

function go() {
  const gap = place.lastIndexOf(' ')
  const offset = Number(place.slice(gap + 1))
  const node = place && view && rowIn(view, place.slice(0, gap))
  // It can be above what is here, as after Rig began anew and told only the newest.
  if (place && !node && view?.first && sought < 20) {
    if (!view.asked) { sought++; more() }
    top = log.scrollTop // or this would pass for a scroll, and the place with it
    return
  }
  sought = 0
  // A row that is gone, or a place another version of this page wrote down.
  if (!node || Number.isNaN(offset)) place = ''
  const atEnd = place === ''
  if (atEnd) log.scrollTop = log.scrollHeight
  // Only if it moved: in WebKit any write undoes a scroll that is still on its way.
  const off = atEnd ? 0 : node.getBoundingClientRect().top - log.getBoundingClientRect().top - offset
  if (Math.abs(off) >= 1) log.scrollTop += off
  top = log.scrollTop
}

/** The first row in sight, and how far its top is from that of the log. */
function here() {
  const edge = log.getBoundingClientRect().top
  const rows = view.node.children
  let [from, to] = [0, rows.length - 1]
  while (from < to) {
    const middle = from + to >> 1
    if (rows[middle].getBoundingClientRect().bottom > edge) to = middle
    else from = middle + 1
  }
  return rows.length === 0 ? '' : `${rows[from].dataset.id} ${Math.round(rows[from].getBoundingClientRect().top - edge)}`
}

const keep = () => { clearTimeout(later); if (target !== null) rig.send({ t: 'place', target, at: place }) }

/** Notes where somebody scrolled to, if they did. */
function look() {
  if (!view || Math.abs(log.scrollTop - top) < 1) return
  const up = log.scrollTop < top
  top = log.scrollTop
  // Close to the end is the end, but not for one who just leaves it.
  place = log.scrollHeight - top - log.clientHeight < (up ? 1 : 80) ? '' : here()
  clearTimeout(later)
  later = setTimeout(keep, 200)
  if (log.scrollTop < 800) more() // before one has to wait for them
}
log.onscroll = look
// From the first notch up nothing pulls back to the end, even before the log has moved.
addEventListener('wheel', ({ deltaY, target }) => { if (deltaY < 0 && place === '' && log.contains(target) && log.scrollTop > 0) place = here() }, { passive: true })
const sizes = new ResizeObserver(go)
sizes.observe(log)

// --- what Rig says

/** Makes the box as high as what is in it, up to what style.css allows. */
function grow(node) {
  node.style.height = ''
  if (node.scrollHeight > node.clientHeight) node.style.height = `${node.scrollHeight}px`
}
const box = boxes(whose => {
  const node = Object.assign(document.createElement('textarea'), { rows: 2, ariaLabel: 'Message', hidden: true })
  node.oninput = () => { box.typed(whose); grow(node) }
  node.onkeydown = event => press(event, whose)
  $('composer').insertBefore(node, $('acts'))
  return node
}, rig.send)
/** Has the conversation and the box of the agent in sight take the place of the others. */
function turn() {
  ;({ target } = box)
  lookAt(target)
  box.of(target).hidden = false
  for (const [whose, node] of box.all) node.hidden = whose !== target
  grow(box.of(target))
}
/** From now on all that is typed and pressed is for `next`, whatever Rig still says of the one before. */
function show(next) {
  if (!next || next.target === target) return
  look()
  keep()
  box.choose(next.target)
  turn()
  place = ''
  opening = true
  hear.pending({ target, pending: [] })
  mark()
  dress()
  go()
  box.of(target).focus()
}
/** Until Rig told where the person read in the conversation in sight. */
let opening = true

/** The border is of the session in sight. One without a word yet has the message box in the middle. */
const sew = embroider($('trim'))
let sewn = null
function dress() {
  const { group } = agents.find(agent => agent.target === target) ?? {}
  if (group && group !== sewn || sewn === null) sew(sewn = group || 'rig')
  if (group || !agents.length) largeOne(group)
  const empty = agents.length || target !== null ? target !== null && !opening && !view.first && !view.seen.length && !$('pending').firstChild : told
  document.body.classList.toggle('home', empty)
  $('none').hidden = agents.length > 0 || target !== null
  $('composer').hidden = target === null
}
/** The colors of a fox: of her line, and of the rest. Which pair it is her genes say. */
const TONES = LOOK === 'ink' ? [['#ffffff', '#7d818c'], ['#ffffff', '#e8793a'], ['#c9ccd4', '#7d818c']] : [['#e8e2d2', '#b8b0a0'], ['#e8e2d2', '#c5824f'], ['#dcba67', '#b8b0a0']]
/** The fox of each session, by its group: bred from its id, or given to it. */
const given = new Map()
const bred = new Map()
const genesFor = group => { if (given.has(group)) return given.get(group); if (!bred.has(group)) bred.set(group, kitOf(INK, stream(seedOf(group) ^ 0x1f0c))); return bred.get(group) }
/** The one of the session in sight, large where nothing was said yet. */
let [her, hers] = [null, null]
function largeOne(group) {
  const g = group ? genesFor(group) : INK
  if (g !== hers) { hers = g; her = foxOn($('fox'), g, TONES) }
}
$('fox').onpointerdown = () => her?.love()
/** The small one in the row, by her canvas. */
const kits = new Map()
function kit(button, { group, state }) {
  const canvas = button.lastChild
  const g = group ? genesFor(group) : INK
  if (kits.get(canvas)?.g !== g) kits.set(canvas, foxOn(canvas, g, TONES))
  kits.get(canvas).state(state === 'Working', !['Working', 'Waiting', 'Starting'].includes(state))
}
addEventListener('pointermove', event => { if (document.body.classList.contains('home')) her?.sees(event.clientX, event.clientY) }, { passive: true })
addEventListener('keydown', event => { if (document.body.classList.contains('home') && $('composer').contains(event.target)) { const at = event.target.getBoundingClientRect(); her?.sees(at.x + at.width / 2, at.y) } })
// Who works wags now and then. Without anyone who does nothing runs.
setInterval(() => { if (document.visibilityState === 'visible') for (const its of kits.values()) its.wags() }, 2600)
const family = foxes($('foxes'), TONES, chosen => {
  const { group } = agents.find(agent => agent.target === target) ?? {}
  if (!group) return
  given.set(group, chosen)
  for (const agent of agents) if (agent.group === group) kit(buttons.get(agent.target), agent)
  largeOne(group)
  her.love()
}, shown => document.body.classList.toggle('foxes', shown))
$('foxes-open').onclick = () => family.open(hers ?? INK)
/** Whether Rig said which agents there are. */
let told = false

/** Says which agent is shown, and offers to stop it while it works. */
let [busy, runs] = [false, null]
function mark() {
  for (const [key, button] of buttons) button.setAttribute('aria-current', key === target)
  const { state, ...agent } = agents.find(agent => agent.target === target) ?? {}
  ;[busy, runs] = [agent.busy, agent.turn ?? null]
  $('talk').hidden = target === null || target === fox || state === 'Unknown'
  $('stop').hidden = runs === null
  $('send').hidden = target === null
  if (target !== null) box.of(target).placeholder = busy ? 'Enter: say it now. Tab: after this turn.' : 'Write to this agent'
}

/** By agent. A button is of one agent for good, so that a list that changes under a finger picks nobody else. */
const buttons = new Map()

const hear = {
  world({ nodes, agents: now, companion }) {
    agents = now
    told = true
    fox = companion
    // Nothing that was read of an agent that is gone stays.
    for (const [key, { node }] of views) {
      if (key === target || agents.some(agent => agent.target === key && agent.state !== 'Unknown')) continue
      sizes.unobserve(node)
      node.remove()
      views.delete(key)
    }
    const bar = $('agents')
    for (const [key, button] of buttons) if (!agents.some(agent => agent.target === key)) { button.remove(); buttons.delete(key); kits.delete(button.lastChild) }
    for (const [i, agent] of agents.entries()) {
      if (!buttons.has(agent.target)) {
        const button = Object.assign(document.createElement('button'), { type: 'button' })
        button.append(row('name', ''), row('status', ''), Object.assign(document.createElement('canvas'), { ariaHidden: true }))
        buttons.set(agent.target, button)
      }
      const name = `${agent.name}${agent.target === fox ? ' (fox)' : ''}`
      const full = `${agent.node} / ${name}`
      // With one machine its name tells nobody anything.
      const words = [nodes.length === 1 && nodes[0].name === agent.node ? name : full, agent.status]
      const button = buttons.get(agent.target)
      if (bar.children[i] !== button) bar.insertBefore(button, bar.children[i] ?? null)
      for (const [j, text] of words.entries()) if (button.children[j].textContent !== text) button.children[j].textContent = text
      button.title = `${full}, ${agent.status}`
      button.dataset.state = agent.state
      button.classList.toggle('old', !!agent.old)
      kit(button, agent)
      button.onclick = () => show(agent)
    }
    $('nodes').replaceChildren(...nodes.filter(node => node.why).map(node => row('', `${node.name}: ${node.why}`)))
    if (fox != null && agents.length && !agents.some(agent => agent.target === fox)) $('nodes').append(row('', 'The agent you talk to cannot be reached now. What you say goes to no other.'))
    mark()
  },
  /** The person is taken to an agent that they had made, or from one that they ended. */
  turn({ target: next }) { show(agents.find(({ target }) => target === next)) },
  drafts({ drafts }) { box.drafts(drafts) },
  chat(chat) {
    // Else it is of one that was in sight before.
    if (!box.isOf(chat.target)) return
    // The box is out of sight while there is no agent, and then takes no focus.
    if (target === null) { turn(); dress(); box.of(target).focus() }
    turnTo(chat)
    if (opening) place = chat.place
    opening = false
    hear.pending(chat)
    mark()
  },
  rows({ target: whose = target, at, rows }) { if (whose === target) put(at, rows) },
  /** Rows above those of a conversation, which need not be the one in sight any more. */
  older({ target: whose, first, rows }) {
    const its = views.get(whose)
    if (!its) return
    its.node.prepend(...rows.map(rowOf))
    its.seen.unshift(...rows.map(told => JSON.stringify(told)))
    Object.assign(its, { first, asked: false })
    offerOlder()
  },
  /** All of a row that was shortened, or `why` there is no more. */
  whole({ target: whose, id, row: told, why }) {
    const its = views.get(whose)
    const node = its && rowIn(its, id)
    if (!node) return
    if (told) node.replaceWith(rowOf({ ...told, cut: false }))
    else Object.assign(node.querySelector('.whole') ?? {}, { textContent: `Shortened. ${why} Show all of it` })
  },
  pending({ target: whose = target, pending }) { if (whose === target) $('pending').replaceChildren(...pending.map(waits)) },
  notice({ text }) {
    const note = row('', text)
    $('notices').append(note)
    setTimeout(() => note.remove(), 8000)
  },
}

// --- what the person does

function press(event, whose) {
  // As in the terminal: Enter says it now, and Tab once the turn is over. Without a turn, Tab goes on to the next control.
  const later = event.key === 'Tab' && box.of(whose).value.trim() !== '' && busy
  if (event.key !== 'Enter' && !later || event.shiftKey || event.isComposing) return
  event.preventDefault()
  if (!box.enter(whose, later ? { queue: true } : {})) return
  grow(box.of(whose))
  place = ''
  keep()
  go()
}
$('composer').onsubmit = event => {
  event.preventDefault()
  if (target === null) return
  if (box.enter(target, {})) { grow(box.of(target)); place = ''; keep(); go() }
  box.of(target).focus()
}
$('talk').onclick = () => rig.send({ t: 'companion', target })
/** Chromium lets no frame take the keys before the window gave them to it. Then they are for the message box, unless something else has them. */
addEventListener('focus', () => { if (target !== null && document.activeElement === document.body) box.of(target).focus() })
/** The turn that ran as the button went down. By the time it is up another can have begun. */
let pressed = null
$('stop').onpointerdown = () => { pressed = { target, turn: runs } }
$('stop').onclick = () => { const now = pressed ?? { target, turn: runs }; pressed = null; rig.send({ t: 'stop', ...now }) }
// Alt with an arrow is the agent before or after, with a digit one of the first nine.
addEventListener('keydown', event => {
  if (!event.altKey || event.isComposing) return
  const step = { ArrowUp: -1, ArrowDown: 1 }[event.key]
  const digit = /^Digit([1-9])$/.exec(event.code)?.[1]
  if (!step && !digit) return
  event.preventDefault()
  const at = agents.findIndex(agent => agent.target === target)
  show(agents[digit ? digit - 1 : (at + step + agents.length) % agents.length])
})

cutName($('name'))
rig.listen(messages => {
  look() // or go() would undo a scroll that was not told of yet
  for (const message of messages) hear[message.t]?.(message)
  dress()
  go()
})
