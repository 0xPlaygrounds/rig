// Rig's window. Rig tells this page what the agents say and do, as data, and
// the page asks for one of four actions: prompt, show, stop, draft. Edit any
// file next to this one and save: Rig tries the result out of sight and shows
// it if it works. README.md in plugins/rig-servo lists every message.
import { element, render } from './markdown.js'

const $ = id => document.getElementById(id)
const [log, input] = [$('log'), $('input')]
let shown = null
let agents = []

// --- the conversation

const live = { thought: element('div', { className: 'thought' }), text: element('div', { className: 'answer' }), tools: element('div', { className: 'thought' }) }
const reply = { thought: '', text: '' }

const draw = {
  user: ({ text, from }) => element('div', { className: 'user' }, ...from ? [element('small', { textContent: from })] : [], text),
  text: ({ text }) => { const node = element('div', { className: 'answer' }); render(node, text); return node },
  thought: ({ text }) => element('div', { className: 'thought', textContent: text }),
  tool({ name, args, output, failed }) {
    const node = element('details', { className: `tool ${failed ? 'failed' : output === null ? 'waiting' : ''}` })
    node.append(element('summary', { textContent: `${name} ${args}`.slice(0, 160) }))
    // Most are never opened, so what is in one waits until it is.
    node.addEventListener('toggle', () => node.append(element('pre', { textContent: `${args}\n\n${output ?? ''}`.trim() })), { once: true })
    return node
  },
}

function follow(change) {
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80
  change()
  if (atEnd) log.scrollTop = log.scrollHeight
}

// --- what Rig says

const hear = {
  hello({ draft }) { input.value = draft; fit() },
  agents(message) {
    ({ shown, agents } = message)
    $('agents').replaceChildren(...agents.map(({ id, name, status, busy, parent, model }, i) => {
      const button = element('button', { type: 'button', className: busy ? 'busy' : '', textContent: `${parent ? '↳ ' : ''}${i + 1} ${name}`, title: [model, status].filter(Boolean).join(' · ') })
      if (id === shown) button.setAttribute('aria-current', 'true')
      button.onclick = () => { rig.send({ t: 'show', agent: id }); input.focus() }
      return button
    }))
    $('stop').hidden = !agents.find(({ id }) => id === shown)?.busy
  },
  items({ at, items }) {
    for (const node of Object.values(live)) node.remove()
    while (log.childNodes.length > at) log.lastChild.remove()
    log.append(...items.map(item => draw[item.k](item)), ...Object.values(live))
  },
  live({ fresh, thought, text, tools }) {
    if (fresh) reply.thought = reply.text = ''
    reply.thought += thought
    reply.text += text
    live.thought.textContent = reply.thought
    render(live.text, reply.text)
    live.tools.textContent = tools.join(', ')
  },
  notice({ level, text }) {
    const node = element('p', { className: level, textContent: text })
    $('notices').append(node)
    setTimeout(() => node.remove(), 8000)
  },
}

// --- what the user does

const show = i => { if (agents[i]) rig.send({ t: 'show', agent: agents[i].id }) }
const stop = () => { if (shown) rig.send({ t: 'stop', agent: shown }) }

/** Keeps what is typed in sight: Servo breaks no word in a text box by itself. */
function fit() {
  const { value } = input
  input.classList.toggle('long', /\S{50}/.test(value))
  input.style.height = ''
  if (value.length > 100 || value.includes('\n')) input.style.height = `${Math.min(input.scrollHeight + 2, innerHeight * .4)}px`
}

input.oninput = () => { fit(); rig.send({ t: 'draft', text: input.value }) }
input.onkeydown = event => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return
  event.preventDefault()
  const text = input.value
  if (!text.trim() || !shown) return
  input.value = ''
  fit()
  rig.send({ t: 'prompt', agent: shown, text })
  rig.send({ t: 'draft', text: '' })
  log.scrollTop = log.scrollHeight
}
$('stop').onclick = stop
addEventListener('keydown', event => {
  if (event.key === 'Escape' && !event.isComposing) stop()
  if (event.altKey && /^[1-9]$/.test(event.key)) { event.preventDefault(); show(event.key - 1) }
})

rig.listen(messages => follow(() => { for (const message of messages) hear[message.t]?.(message) }))
input.focus()
