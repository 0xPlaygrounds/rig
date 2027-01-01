// A client without an engine, written apart from ui/. If it passes, a trace
// asks for nothing that only a browser has, and a native one can take its place.
export async function open() {
  let agents = [], nodes = [], fox = null, target = null, told = [], pending = [], input = '', notices = []
  const said = []
  let first = 0
  // Until the chosen conversation is told: what is typed goes behind its draft.
  let opening = true
  const show = agent => {
    if (agent.target === target) return
    ;({ target } = agent)
    ;[opening, input, told, pending, first] = [true, '', [], [], 0]
    said.push({ t: 'show', target })
  }
  const drawn = ({ kind, text, call, cut }) => `${kind === 'kept' ? 'goes with your next message: ' : ''}${text} ${call ? `${call.status} ${call.status === 'uncertain' ? 'not known whether this happened' : ''} ${call.tool}` : ''}${cut ? ' Shortened. Show all of it' : ''}`.trim()
  const rows = () => [
    ...agents.map(({ node, name, status }) => `${node} ${name}, ${status}`), ...nodes.map(({ why }) => why ?? ''),
    ...fox !== null && !agents.some(agent => agent.target === fox) ? ['The agent you talk to cannot be reached now'] : [],
    ...first ? [`${first} older messages`] : [], ...told.map(drawn), ...pending.map(({ text, state, why }) => `${state}${why ? ` (${why})` : ''}: ${text}`), ...notices,
  ]
  const hear = {
    world(message) { ({ agents, nodes, companion: fox = null } = message) },
    chat(message) {
      if (message.target === null || (target ?? message.target) !== message.target) return
      ;({ target, rows: told, pending, first = 0 } = message)
      if (!opening) return
      opening = false
      const typed = input
      input = [message.draft, typed].filter(Boolean).join('\n')
      if (typed) said.push({ t: 'draft', target, text: input })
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
    async press(words) {
      const turn = agents.find(agent => agent.target === target)?.turn
      const agent = agents.find(({ node, name }) => words.every(word => `${node} ${name}`.includes(word)))
      const short = words.includes('Shortened') && told.find(({ cut }) => cut)
      if (words.includes('older') && first) said.push({ t: 'older', target })
      else if (short) said.push({ t: 'whole', target, id: short.id })
      else if (agent) show(agent)
      else if (words.includes('Dismiss')) said.push({ t: 'dismiss', target, id: pending.find(({ id, state }) => id && state !== 'sending').id })
      else if (words.includes('Talk')) said.push({ t: 'companion', target })
      else if (turn && words.includes('Stop')) said.push({ t: 'stop', target, turn })
      else throw new Error(`Nothing is labelled ${words.join(' ')}`)
    },
    async write(text) { input += text; said.push({ t: 'draft', target, text: input, ...opening && { joins: true } }) },
    async enter() {
      said.push({ t: 'prompt', target, text: input })
      input = ''
    },
    box: async () => input,
    async settle() {},
    async key(chord) {
      if (chord === 'Tab') { said.push({ t: 'prompt', target, text: input, queue: true }); input = ''; return }
      const at = agents.findIndex(agent => agent.target === target)
      const step = { 'Alt+ArrowUp': -1, 'Alt+ArrowDown': 1 }[chord]
      show(agents[(at + step + agents.length) % agents.length])
    },
    screen: async () => ({ readable: rows().filter(Boolean), laid: rows().filter(Boolean) }),
    async close() {},
  }
}
