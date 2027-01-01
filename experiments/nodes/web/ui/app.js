// The editable client. Rig tells it what to show and it may ask for five
// things: prompt, show, stop, draft, place. It keeps nothing that would be
// missed: a replacement is told everything again. ../README.md lists the
// messages.
import { render } from './markdown.js'

const $ = id => document.getElementById(id)
const [log, input] = [$('log'), $('input')]
const row = (className, textContent) => Object.assign(document.createElement('div'), { className, textContent })

let agents = []
let target = null

// --- conversations. One that was drawn stays, hidden, so that going back to it
// draws only what is new. style.css leaves out of the layout what is far away.

const KEPT = 24
/** By target, the one looked at longest ago first. */
const views = new Map()
let view = null

const draw = {
  user: ({ text }) => row('user', text),
  text({ text }) { const node = row('answer', ''); render(node, text); return node },
  thought: ({ text }) => row('thought', text),
  /** One line and a little of its output, until it is opened. All of it is there to be found. */
  tool({ name, args, output, status = output === null ? 'running' : 'done' }) {
    const node = row(`tool ${status}`, '')
    // No <button>, as what is in one cannot be selected.
    const head = row('head', `${ENDED[status] ?? 'how it ended was not understood:'} ${name} ${args}`.trim())
    const toggle = () => head.setAttribute('aria-expanded', node.classList.toggle('open'))
    for (const [attribute, value] of Object.entries({ role: 'button', tabindex: 0, 'aria-expanded': false })) head.setAttribute(attribute, value)
    head.onclick = () => { if (getSelection().isCollapsed) toggle() }
    head.onkeydown = event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); toggle() } }
    node.append(head, row('output', output ?? ''))
    return node
  },
}
const ENDED = { running: 'running:', done: '', failed: 'failed:', refused: 'refused, did not run:', uncertain: 'not known whether this happened:' }

function fresh() {
  const node = row('chat', '')
  const reply = row('answer', '')
  node.append(reply)
  log.append(node)
  sizes.observe(node)
  return { node, reply, said: '', seen: [] }
}

/** Puts `items` in place of all from `at` on. */
function put(at, items) {
  const { node, reply, seen } = view
  reply.remove()
  while (node.childNodes.length > at) node.lastChild.remove()
  seen.splice(at, seen.length, ...items.map(item => JSON.stringify(item)))
  node.append(...items.map(item => draw[item.k](item)), reply)
}

function say(text) {
  view.said = text
  render(view.reply, text)
}

/** Shows the conversation of `chat`, and draws what is not as it was. */
function turnTo({ target, items }) {
  if (view) view.node.hidden = true
  view = views.get(target) ?? fresh()
  views.delete(target)
  views.set(target, view)
  view.node.hidden = false
  if (views.size > KEPT) {
    const [oldest, { node }] = views.entries().next().value
    sizes.unobserve(node)
    node.remove()
    views.delete(oldest)
  }
  let same = 0
  while (same < items.length && view.seen[same] === JSON.stringify(items[same])) same++
  put(same, items.slice(same))
  say('')
}

// --- where the person reads. Heights of what is far away are a guess until it
// is near, so the place is kept as a row and an offset and not as a number.

/** '' is the end, and stays there as the chat grows. Else `row:offset`. */
let place = ''
/** Where go() left the log: elsewhere, somebody scrolled. */
let top = 0
let later

function go() {
  const [at, offset] = place.split(':').map(Number)
  const node = place && view?.node.children[at]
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
  return `${from}:${Math.round(rows[from].getBoundingClientRect().top - edge)}`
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
}
log.onscroll = look
// From the first notch up nothing pulls back to the end, even before the log has moved.
// Heard on the window: on the log itself, WebKit lays out all of a long chat anew on each return to it.
addEventListener('wheel', ({ deltaY, target }) => { if (deltaY < 0 && place === '' && log.contains(target) && log.scrollTop > 0) place = here() }, { passive: true })
const sizes = new ResizeObserver(go)
sizes.observe(log)

// --- what Rig says

/** The agent asked for last, until it is shown: who presses a key twice goes two on. */
let wanted = null
const show = next => { if (next) { look(); keep(); wanted = next.target; rig.send({ t: 'show', target: next.target }) } }

/** Says which agent is shown, and offers to stop it while it works. */
function mark() {
  for (const [i, button] of [...$('agents').children].entries()) button.setAttribute('aria-current', agents[i].target === target)
  $('stop').hidden = !agents.find(agent => agent.target === target)?.busy
}

const hear = {
  world({ nodes, agents: now, companion }) {
    agents = now
    // The buttons stay, or a click that began on one would end on another.
    const bar = $('agents')
    while (bar.children.length > agents.length) bar.lastChild.remove()
    while (bar.children.length < agents.length) {
      const button = Object.assign(document.createElement('button'), { type: 'button' })
      button.append(row('name', ''), row('status', ''))
      bar.append(button)
    }
    for (const [i, agent] of agents.entries()) {
      const fox = agent.target === companion ? ' (fox)' : ''
      const words = [`${agent.node} / ${agent.name}${fox}`, agent.status]
      const button = bar.children[i]
      for (const [j, text] of words.entries()) if (button.children[j].textContent !== text) button.children[j].textContent = text
      button.title = words.join(', ')
      button.dataset.state = agent.state ?? ''
      button.onclick = () => show(agent)
    }
    $('nodes').replaceChildren(...nodes.filter(node => node.why).map(node => row('', `${node.name}: ${node.why}`)))
    mark()
  },
  chat(chat) {
    const moved = chat.target !== target
    if (moved) keep()
    // The same conversation told again must not undo what was typed meanwhile.
    if (chat.target !== target) input.value = chat.draft
    target = chat.target
    if (wanted === target) wanted = null
    turnTo(chat)
    if (moved) place = chat.place ?? ''
    hear.pending(chat)
    mark()
  },
  items({ at, items }) { put(at, items) },
  live({ fresh, text }) { say(fresh ? text : view.said + text) },
  pending({ pending }) { $('pending').replaceChildren(...pending.map(({ text, state, why }) => row('', `${state}${why ? ` (${why})` : ''}: ${text}`))) },
  notice({ text }) {
    const note = row('', text)
    $('notices').append(note)
    setTimeout(() => note.remove(), 8000)
  },
}

// --- what the person does

input.oninput = () => rig.send({ t: 'draft', target, text: input.value })
input.onkeydown = event => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return
  event.preventDefault()
  const text = input.value
  if (!text.trim() || target === null) return
  input.value = ''
  rig.send({ t: 'prompt', target, text }) // which ends the draft too
  place = ''
  keep()
  go()
}
$('stop').onclick = () => rig.send({ t: 'stop', target })
// Alt with an arrow is the agent before or after, with a digit one of the first nine.
addEventListener('keydown', event => {
  if (!event.altKey || event.isComposing) return
  const step = { ArrowUp: -1, ArrowDown: 1 }[event.key]
  const digit = /^Digit([1-9])$/.exec(event.code)?.[1]
  if (!step && !digit) return
  event.preventDefault()
  const at = agents.findIndex(agent => agent.target === (wanted ?? target))
  show(agents[digit ? digit - 1 : (at + step + agents.length) % agents.length])
})

rig.listen(messages => {
  look() // or go() would undo a scroll that was not told of yet
  for (const message of messages) hear[message.t]?.(message)
  go()
})
input.focus()
