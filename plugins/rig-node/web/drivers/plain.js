// A client without an engine, written apart from ui/. If it passes, a trace
// asks for nothing that only a browser has, and a native one can take its place.
export async function open() {
  let agents = [], nodes = [], fox = null, target = null, told = [], pending = [], notices = []
  const said = []
  let first = 0
  // What is typed, by agent.
  let words = {}
  const show = agent => {
    if (agent.target === target) return
    ;({ target } = agent)
    ;[told, pending, first] = [[], [], 0]
    said.push({ t: 'show', target })
  }
  const send = more => { said.push({ t: 'prompt', target, text: words[target], ...more }); words[target] = '' }
  const drawn = ({ kind, text, call, cut }) => `${kind === 'kept' ? 'goes with your next message: ' : ''}${text} ${call ? `${call.status} ${call.status === 'uncertain' ? 'not known whether this happened' : ''} ${call.tool}` : ''}${cut ? ' Shortened. Show all of it' : ''}`.trim()
  const rows = () => [
    ...agents.map(({ node, name, status }) => `${node} ${name}, ${status}`), ...nodes.map(({ why }) => why ?? ''),
    ...fox !== null && !agents.some(agent => agent.target === fox) ? ['The agent you talk to cannot be reached now'] : [],
    ...first ? [`${first} older messages`] : [], ...told.map(drawn), ...pending.map(({ text, state, why }) => `${state}${why ? ` (${why})` : ''}: ${text}`), ...notices,
  ]
  const hear = {
    world(message) { ({ agents, nodes, companion: fox = null } = message) },
    drafts({ drafts }) { words = { ...drafts, ...words } },
    chat(message) {
      if (message.target === null || (target ?? message.target) !== message.target) return
      ;({ target, rows: told, pending, first = 0 } = message)
    },
    rows({ target: whose = target, at, rows: rest }) { if (whose === target) told = [...told.slice(0, at), ...rest] },
    older(message) { ({ first } = message); told = [...message.rows, ...told] },
    whole({ id, row }) { told = told.map(old => old.id === id ? { ...row, cut: false } : old) },
    pending(message) { if ((message.target ?? target) === target) ({ pending } = message) },
    notice({ text }) { notices.push(text) },
  }
  return {
    said,
    fault() {},
    async tell(messages) { for (const message of messages) hear[message.t]?.(message) },
    async count(word) {
      const there = rows().reduce((sum, row) => sum + row.split(word).length - 1, 0)
      return { there, seen: there }
    },
    async press(labels) {
      const turn = agents.find(agent => agent.target === target)?.turn
      const agent = agents.find(({ node, name }) => labels.every(word => `${node} ${name}`.includes(word)))
      const short = labels.includes('Shortened') && told.find(({ cut }) => cut)
      if (labels.includes('older') && first) said.push({ t: 'older', target })
      else if (short) said.push({ t: 'whole', target, id: short.id })
      else if (agent) show(agent)
      else if (labels[0].startsWith('Send')) said.push({ t: 'again', target, id: pending.find(({ sends }) => sends).id })
      else if (labels.includes('Dismiss')) said.push({ t: 'dismiss', target, id: pending.find(({ id, state }) => id && state !== 'sending').id })
      else if (labels.includes('Talk')) said.push({ t: 'companion', target })
      else if (turn && labels.includes('Stop')) said.push({ t: 'stop', target, turn })
      else throw new Error(`Nothing is labelled ${labels.join(' ')}`)
    },
    async write(text) { words[target] = (words[target] ?? '') + text; said.push({ t: 'draft', target, text: words[target] }) },
    async enter() { send() },
    box: async () => words[target] ?? '',
    async settle() {},
    async key(chord) {
      if (chord === 'Tab') return send({ queue: true })
      const at = agents.findIndex(agent => agent.target === target)
      const step = { 'Alt+ArrowUp': -1, 'Alt+ArrowDown': 1 }[chord]
      show(agents[(at + step + agents.length) % agents.length])
    },
    screen: async () => ({ readable: rows().filter(Boolean), laid: rows().filter(Boolean) }),
    async close() {},
  }
}
