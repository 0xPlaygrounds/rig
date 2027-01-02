// The editable client. Rig tells it what to show and it may ask for ten things:
// prompt, show, stop, draft, place, older, whole, companion, dismiss, again. All
// that the person did is told to Rig at once, and a replacement is told everything
// again. ../README.md lists the messages.
import { byFinger } from './asked.js'
import { controls } from './controls.js'
import { boxes } from './boxes.js'
import * as code from './code.js'
import { cutName, embroider } from './cloth.js'
import { foxes } from './foxes.js'
import { INK, fox as foxOn, head, genesOf } from './ink.js'
import { called, lined, render } from './markdown.js'
import { parts } from './parts.js'

code.start(rig.send)
const $ = id => document.getElementById(id)
const log = $('log')
const long = (className, text) => { const node = row(className, ''); node.append(...lined(text)); return node }
const row = (className, textContent) => Object.assign(document.createElement('div'), { className, textContent })

/** What the parts in files of their own hook into. */
const hooks = []
const each = (what, ...given) => { for (const part of hooks) part[what]?.(...given) }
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
    const { label, given, edits } = called(tool, args)
    const node = row(`tool ${status}`, '')
    // No <button>, as what is in one cannot be selected.
    const head = row('head', `${ENDED[status] ?? 'how it ended was not understood:'} ${label}`.trim())
    const toggle = () => head.setAttribute('aria-expanded', node.classList.toggle('open'))
    for (const [attribute, value] of Object.entries({ role: 'button', tabindex: 0, 'aria-expanded': false })) head.setAttribute(attribute, value)
    head.onclick = () => { if (getSelection().isCollapsed) toggle() }
    head.onkeydown = event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); toggle() } }
    const command = given?.command
    if (typeof command === 'string' && head.textContent.includes(command)) code.paint(head, 'bash', command, [[head.firstChild, -head.textContent.indexOf(command)]])
    node.append(head)
    if (edits.length) { const box = row('output edits', ''); code.change(box, edits, given.path); node.append(box) }
    const diff = code.unified(text)
    if (diff) { const box = row('output edits', ''); code.change(box, diff); node.append(box); return node }
    const output = long('output', text)
    const [named, length] = code.outputOf(tool, given, text) ?? []
    if (named) code.all(output, named, length)
    node.append(output)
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
  each('row', told, node)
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
  document.body.classList.toggle('writes', node.value !== '')
}
const box = boxes(whose => {
  const node = Object.assign(document.createElement('textarea'), { rows: 1, ariaLabel: 'Message', hidden: true })
  node.oninput = () => { box.typed(whose); grow(node); if (walk && walk.shows !== node.value) leaveHistory() }
  node.onkeydown = event => press(event, whose)
  $('line').insertBefore(node, $('send'))
  return node
}, action => page.send(action))
/** Has the conversation and the box of the agent in sight take the place of the others. */
function turn() {
  leaveHistory()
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
  toLine()
}
/** Gives the keys to the line after something else was pressed. After a finger it gets them only when it is tapped itself. */
function toLine() { if (target !== null && !byFinger()) box.of(target).focus() }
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
  $('status').hidden = target === null
  $('composer').hidden = target === null
}
/** The colors of a fox: of her line, and of the rest. Which pair it is her genes say. */
const TONES = [['#ffffff', '#7d818c'], ['#ffffff', '#f08a4b'], ['#c9ccd4', '#7d818c']]
/** Keep the same animation across lists until the session changes its fox. */
const coats = new Map()
const genesFor = group => coats.get(group)?.genes ?? INK
function dressFoxes() {
  const seen = new Set()
  for (const { group, fox } of agents) {
    if (!group || seen.has(group)) continue
    seen.add(group)
    const code = fox?.genes
    if (coats.get(group)?.code !== code) coats.set(group, { code, genes: code ? genesOf(code) : INK })
  }
  for (const group of coats.keys()) if (!seen.has(group)) coats.delete(group)
}
/** The one of the session in sight, large where nothing was said yet. */
let [her, hers] = [null, null]
function largeOne(group) {
  const g = group ? genesFor(group) : INK
  if (g !== hers) { her?.stop(); hers = g; her = foxOn($('fox'), g, TONES) }
}
$('fox').onpointerdown = () => her?.love()
/** Her head in the row: awake while her agent works or asks, and in the colors of its place. */
const heads = new WeakMap()
function kit(button, { group, state, target: whose }) {
  const g = group ? genesFor(group) : INK
  const [awake, here] = [['Working', 'Waiting', 'Starting'].includes(state), whose === target]
  const now = [g, awake, here]
  if (heads.get(button)?.every((it, i) => it === now[i])) return
  heads.set(button, now)
  head(button.firstChild, g, here ? '#000000' : awake ? '#ffffff' : '#a3a7b1', here ? '#ffffff' : '#101114', awake)
}
addEventListener('pointermove', event => { if (document.body.classList.contains('home')) her?.sees(event.clientX, event.clientY) }, { passive: true })
addEventListener('keydown', event => { if (document.body.classList.contains('home') && $('composer').contains(event.target)) { const at = event.target.getBoundingClientRect(); her?.sees(at.x + at.width / 2, at.y) } })
const family = foxes($('foxes'), TONES, chosen => {
  const { group } = agents.find(agent => agent.target === target) ?? {}
  if (!group) return
  coats.set(group, { code: coats.get(group)?.code, genes: chosen })
  for (const agent of agents) if (agent.group === group) kit(buttons.get(agent.target), agent)
  largeOne(group)
  her.love()
}, shown => document.body.classList.toggle('foxes', shown))
/** Whether Rig said which agents there are. */
let told = false

/** Says which agent is shown, and offers to stop it while it works. */
let [busy, runs] = [false, null]
function mark() {
  for (const [key, button] of buttons) { button.setAttribute('aria-current', key === target); const its = agents.find(agent => agent.target === key); if (its) kit(button, its) }
  const agent = agents.find(agent => agent.target === target) ?? {}
  ;[busy, runs] = [agent.busy, agent.turn ?? null]
  $('talk').hidden = target === null || target === fox || agent.state === 'Unknown'
  $('stop').hidden = runs === null
  $('hints').textContent = busy ? 'Enter steers · Tab sends after the turn · Esc stops · Shift+Enter new line · / commands · Ctrl+B commands' : 'Enter sends · Shift+Enter new line · Up earlier words · / commands · Ctrl+B commands'
  says(agent)
  each('mark', agent)
}
/** The line of status: the model, what the agent does and since when, who else works, and how full the context is. */
function says({ about, status = '', state }) {
  const text = (id, now) => { if ($(id).textContent !== now) $(id).textContent = now }
  const [works, asks] = [state === 'Working', state === 'Waiting']
  text('model', about?.model?.split('/').at(-1) ?? '')
  text('effort', about?.effort ?? '')
  const seconds = about && works ? Math.max(0, Math.floor((Date.now() - about.since) / 1000)) : 0
  const long = seconds >= 60 ? ` ${Math.floor(seconds / 60)}m ${seconds % 60}s` : seconds > 2 ? ` ${seconds}s` : ''
  text('doing', works && about ? `● ${about.doing}…${long}` : asks ? `? ${status}` : status)
  $('doing').classList.toggle('asks', asks)
  const others = agents.filter(agent => agent.target !== target)
  const [busy, asking] = [others.filter(agent => agent.state === 'Working').length, others.filter(agent => agent.state === 'Waiting').length]
  text('asking', asking ? `${asking} asks you` : '')
  text('others', busy ? `${busy} other${busy > 1 ? 's' : ''} working` : '')
  text('context', about?.context != null ? `${about.context}% context` : '')
}
setInterval(() => { if (busy && document.visibilityState === 'visible') says(agents.find(agent => agent.target === target) ?? {}) }, 1000)
/** As in the terminal: works, asks, ended since the person looked. */
const SIGN = { Working: '●', Starting: '○', Waiting: '?', Failed: '✗', Uncertain: '✗', Unknown: '–' }

/** By agent. A button is of one agent for good, so that a list that changes under a finger picks nobody else. */
const buttons = new Map()

const hear = {
  world({ nodes, agents: now, companion }) {
    agents = now
    dressFoxes()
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
    for (const [key, button] of buttons) if (!agents.some(agent => agent.target === key)) { button.remove(); buttons.delete(key) }
    for (const [i, agent] of agents.entries()) {
      if (!buttons.has(agent.target)) {
        const button = Object.assign(document.createElement('button'), { type: 'button' })
        button.append(Object.assign(document.createElement('canvas'), { ariaHidden: true }), row('name', ''), row('mark', ''))
        buttons.set(agent.target, button)
      }
      const full = `${agent.node} / ${agent.name}${agent.target === fox ? ' (fox)' : ''}`
      // With one machine its name tells nobody anything.
      const words = [`${agent.number ? `${agent.number}:` : ''}${nodes.length === 1 && nodes[0].name === agent.node ? '' : `${agent.node} / `}${agent.name}`, SIGN[agent.state] ?? (agent.unseen ? '*' : '')]
      const button = buttons.get(agent.target)
      if (bar.children[i] !== button) bar.insertBefore(button, bar.children[i] ?? null)
      for (const [j, text] of words.entries()) if (button.children[j + 1].textContent !== text) button.children[j + 1].textContent = text
      button.title = `${full}, ${agent.status}`
      button.ariaLabel = button.title
      button.dataset.state = agent.state
      button.classList.toggle('old', !!agent.old)
      button.onclick = () => show(agent)
    }
    $('nodes').replaceChildren(...nodes.filter(node => node.why).map(node => row('', `${node.name}: ${node.why}`)))
    if (fox != null && agents.length && !agents.some(agent => agent.target === fox)) $('nodes').append(row('', 'The agent you talk to cannot be reached now. What you say goes to no other.'))
    mark()
  },
  /** The person wants to see the foxes. */
  foxes() { family.open(hers ?? INK) },
  drafts({ drafts, carets, answers }) { box.drafts(drafts, carets, answers) },
  chat(chat) {
    // Else it is of one that was in sight before.
    if (!box.isOf(chat.target)) return
    // The box is out of sight while there is no agent, and then takes no focus.
    if (target === null) { turn(); dress(); page.rest() }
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
  painted: code.painted,
  pending({ target: whose = target, pending }) { if (whose === target) $('pending').replaceChildren(...pending.map(waits)) },
  notice({ text }) {
    const note = row('', text)
    $('notices').append(note)
    setTimeout(() => note.remove(), 8000)
  },
}

// --- what the person does

/** Without the line part, only words sent in this conversation are available. */
let walk = null
function leaveHistory() {
  if (walk?.at) page.keep?.(walk.own, walk.target)
  walk = null
}
function recall(by, written) {
  const { value } = page.line
  if (walk && walk.shows !== value) leaveHistory()
  if (!written && !walk && (value || by < 0)) return false
  if (!walk) {
    const all = written ? written() : page.rows.filter(({ kind, by }) => kind === 'user' && !by).map(({ text }) => text).reverse()
    if (!all.length) return true
    walk = { all, target, at: 0, own: value, shows: value }
  }
  const { all, own } = walk
  const at = Math.max(0, Math.min(all.length, walk.at + by))
  if (at === walk.at) return true
  const shows = at ? all[at - 1] : own
  Object.assign(walk, { at, shows })
  page.write(shows, 0, value.length)
  return true
}
function press(event, whose) {
  if (!event.isComposing && event.key === 'Escape') {
    const close = ($('confirmation').hidden ? null : $('confirmation').oncancel) ?? $('composer').querySelector('.over')?.oncancel
    if (close) { close(); return event.preventDefault() }
  }
  // A part may take a key of the line, such as one that moves in a list over it.
  if (!event.isComposing && hooks.some(part => part.key?.(event, box.of(whose)))) return event.preventDefault()
  const plain = !event.isComposing && !event.ctrlKey && !event.altKey && !event.metaKey
  if (plain && event.key === 'Escape') { event.preventDefault(); if (runs !== null) rig.send({ t: 'stop', target, turn: runs }); return }
  const edge = { ArrowUp: 1, ArrowDown: -1 }[event.key]
  if (plain && edge && !event.shiftKey && recall(edge)) return event.preventDefault()
  // As in the terminal: Enter says it now, and Tab once the turn is over. Without a turn, Tab goes on to the next control.
  const later = event.key === 'Tab' && box.of(whose).value.trim() !== '' && busy
  if (event.key !== 'Enter' && !later || event.shiftKey || event.isComposing) return
  event.preventDefault()
  submit(whose, later, event)
}
/** Says what is in the line, unless a part takes it, such as a command. */
function submit(whose, later, event) {
  // A held key can outlast a branch and reach another draft.
  if (event?.repeat || page.reading?.(whose)) return
  if (hooks.some(part => part.takes?.(box.of(whose))) || !box.enter(whose, later ? { queue: true } : {})) return
  leaveHistory()
  grow(box.of(whose))
  place = ''
  keep()
  go()
}
// A finger that sends leaves the keys, and the keyboard on the screen, where they are.
$('send').onmousedown = event => event.preventDefault()
/** What is pressed with one agent in sight does nothing for another that is in sight as the finger goes up. Stop remembers whom it is for. */
let began = null
addEventListener('pointerdown', () => { began = target }, true)
addEventListener('click', event => {
  if (!event.detail || began === target || $('stop').contains(event.target)) return
  event.preventDefault()
  event.stopImmediatePropagation()
}, true)
/** A key that is held does its work once, unless it writes or goes somewhere in a text. Else Enter would send after it chose, and F9 close one agent after the other. */
addEventListener('keydown', event => {
  const { key, repeat, ctrlKey, altKey, metaKey, shiftKey } = event
  if (!repeat || event.isComposing || /^(Process|Dead|Unidentified)$/.test(key) || event.target.closest?.('.held-terminal')) return
  if (/^(Arrow\w+|Home|End|Page\w+|Backspace|Delete)$/.test(key) || key === 'Enter' && shiftKey) return
  if (key.length === 1 && !altKey && (!ctrlKey && !metaKey || /^[zynpj]$/i.test(key))) return
  event.preventDefault()
  event.stopImmediatePropagation()
}, true)
$('send').onclick = () => {
  if (target === null) return
  // First, as a command may open something that takes the keys.
  toLine()
  submit(target)
}
$('talk').onclick = () => rig.send({ t: 'companion', target })
/** Chromium lets no frame take the keys before the window gave them to it. Then they are for the message box, unless something else has them. */
// The keyboard on the screen takes half of the page. Where one writes stays in sight.
addEventListener('resize', () => { const has = document.activeElement; if (has?.matches('input, textarea')) has.scrollIntoView({ block: 'nearest' }) })
addEventListener('focus', () => { if (document.activeElement === document.body) toLine() })
// A click in the conversation takes the keys from the box, so that one can select and copy, and so does a finger on a name. What is typed or pasted next is a message again.
addEventListener('keydown', event => {
  const { key, ctrlKey, metaKey, altKey, isComposing } = event
  const has = document.activeElement
  if (target === null || isComposing || altKey || has !== document.body && (key === ' ' || !has.matches(':is(#agents, #kin, #status, #line) button'))) return
  if (ctrlKey || metaKey ? key.toLowerCase() === 'v' : key.length === 1) box.of(target).focus()
})
/** The turn that ran as the button went down. By the time it is up another can have begun. */
let pressed = null
$('stop').onpointerdown = () => { pressed = { target, turn: runs } }
$('stop').onclick = () => { const now = pressed ?? { target, turn: runs }; pressed = null; rig.send({ t: 'stop', ...now }) }
// Alt+PageUp and Alt+PageDown include helpers. Alt with a digit goes by number.
addEventListener('keydown', event => {
  if (!event.altKey || event.isComposing) return
  const step = { PageUp: -1, PageDown: 1 }[event.key]
  const digit = /^Digit([1-9])$/.exec(event.code)?.[1]
  if (!step && !digit) return
  event.preventDefault()
  const at = agents.findIndex(agent => agent.target === target)
  // The helpers of an agent are in the list too, and have no number.
  show(digit ? agents.find(({ number }) => number === Number(digit)) : agents[(at + step + agents.length) % agents.length])
})

// --- the parts in files of their own

/** What a part can use. It asks for what is now, and keeps nothing of it. */
const page = {
  $, row, show, recall, leaveHistory,
  get recalling() { return walk?.shows === this.line.value },
  /** Asks the node: `page.call(page.target, { op: 'commands' })`. Gives its answer, or fails with `{ text, why }`. */
  call: rig.call,
  /** The key of the agent in sight, the agent, and all of them. */
  get target() { return target },
  get agent() { return agents.find(agent => agent.target === target) },
  get agents() { return agents },
  /** The rows of the conversation in sight, as Rig told them. */
  get rows() { return view?.seen.map(told => JSON.parse(told)) ?? [] },
  /** The line to write in, and a way to write there as the person would. */
  get line() { return target === null ? null : box.of(target) },
  write(text, from = this.line.selectionStart, to = this.line.selectionEnd) { const { line } = this; line.focus(); line.setRangeText(text, from, to, 'end'); line.dispatchEvent(new InputEvent('input', { bubbles: true })) },
  /** Puts `text` before what is in the line of `whose`, who need not be in sight. */
  put(whose, text) { const line = box.of(whose); line.value = [text, line.value].filter(words => words.trim()).join('\n\n'); box.typed(whose); if (whose === target) grow(line) },
  notice: text => hear.notice({ text }),
  /** Sends what is in the line, as Enter does. */
  submit: () => submit(target),
  /** Puts `node` over the line to write in, until the function that it gives is called. */
  over(node) {
    node.classList.add('over')
    $('composer').prepend(node)
    return () => { node.remove(); page.rest() }
  },
  toLine,
  /** Gives the keys to the line, or to `node`, if nothing in sight has them. */
  rest(node) {
    const has = document.activeElement
    if (!has || has === document.body || has.disabled || !has.getClientRects().length) node ? node.focus() : toLine()
  },
}
const commands = () => hooks.flatMap(part => part.commands ?? [])
Object.assign(page, controls(page, commands, hear, () => each('hearPrefix')))
hooks.push(...parts.map(part => part(page) ?? {}))

cutName($('name'))
rig.listen(messages => {
  look() // or go() would undo a scroll that was not told of yet
  for (const message of messages) { hear[message.t]?.(message); for (const part of hooks) part.hear?.[message.t]?.(message) }
  page.arrivals()
  dress()
  go()
})
