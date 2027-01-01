// The page of c1597ad4a, kept as the baseline. Only Markdown was added, and
// room for 20 agents, so that both pages draw the same things.
import { render } from './markdown.js'

const $ = id => document.getElementById(id)
const [log, input] = [$('log'), $('input')]
const row = (className, textContent) => Object.assign(document.createElement('div'), { className, textContent })

let agents = []
let target = null
let said = ''
const reply = row('answer', '')

const draw = {
  user: ({ text }) => row('user', text),
  text({ text }) { const node = row('answer', ''); render(node, text); return node },
  thought: ({ text }) => row('thought', text),
  tool: ({ name, args, output }) => row('tool', `${name} ${args}\n${output ?? 'running'}`),
}

function put(at, items) {
  reply.remove()
  while (log.childNodes.length > at) log.lastChild.remove()
  log.append(...items.map(item => draw[item.k](item)), reply)
}

/** Says which agent is shown, and offers to stop it while it works. */
function mark() {
  for (const [i, button] of [...$('agents').children].entries()) button.setAttribute('aria-current', agents[i].target === target)
  $('stop').hidden = !agents.find(agent => agent.target === target)?.busy
}

const hear = {
  world({ nodes, agents: now, companion }) {
    agents = now
    $('agents').replaceChildren(...agents.map(agent => {
      const fox = agent.target === companion ? ' (fox)' : ''
      const button = Object.assign(document.createElement('button'), { type: 'button', textContent: `${agent.node} / ${agent.name}${fox}${agent.status === 'idle' ? '' : `, ${agent.status}`}` })
      button.onclick = () => rig.send({ t: 'show', target: agent.target })
      return button
    }))
    $('nodes').replaceChildren(...nodes.filter(node => node.why).map(node => row('', `${node.name}: ${node.why}`)))
    mark()
  },
  chat(chat) {
    // The same conversation told again must not undo what was typed meanwhile.
    if (chat.target !== target) input.value = chat.draft
    target = chat.target
    said = ''
    render(reply, said)
    put(0, chat.items)
    hear.pending(chat)
    mark()
  },
  items({ at, items }) { put(at, items) },
  live({ fresh, text }) { said = fresh ? text : said + text; render(reply, said) },
  pending({ pending }) { $('pending').replaceChildren(...pending.map(({ text, state, why }) => row('', `${state}${why ? ` (${why})` : ''}: ${text}`))) },
  notice({ text }) {
    const note = row('', text)
    $('notices').append(note)
    setTimeout(() => note.remove(), 8000)
  },
}

input.oninput = () => rig.send({ t: 'draft', target, text: input.value })
input.onkeydown = event => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return
  event.preventDefault()
  const text = input.value
  if (!text.trim() || target === null) return
  input.value = ''
  rig.send({ t: 'prompt', target, text }) // which ends the draft too
}
$('stop').onclick = () => rig.send({ t: 'stop', target })

rig.listen(messages => {
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80
  for (const message of messages) hear[message.t]?.(message)
  if (atEnd) log.scrollTop = log.scrollHeight
})
input.focus()
