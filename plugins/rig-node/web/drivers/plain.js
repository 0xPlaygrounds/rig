// A client without an engine, written apart from ui/. If it passes, a trace
// asks for nothing that only a browser has, and a native one can take its place.
export async function open() {
  let agents = [], nodes = [], fox = null, target = null, told = [], pending = [], input = '', notices = []
  const said = []
  let first = 0
  const drawn = ({ kind, text, call, cut }) => `${kind === 'kept' ? 'goes with your next message: ' : ''}${text} ${call ? `${call.status} ${call.status === 'uncertain' ? 'not known whether this happened' : ''} ${call.tool}` : ''}${cut ? ' Shortened. Show all of it' : ''}`.trim()
  const rows = () => [
    ...agents.map(({ node, name, status }) => `${node} ${name}, ${status}`), ...nodes.map(({ why }) => why ?? ''),
    ...fox !== null && !agents.some(agent => agent.target === fox) ? ['The agent you talk to cannot be reached now'] : [],
    ...first ? [`${first} older messages`] : [], ...told.map(drawn), ...pending.map(({ text, state, why }) => `${state}${why ? ` (${why})` : ''}: ${text}`), ...notices,
  ]
  const hear = {
    world(message) { ({ agents, nodes, companion: fox = null } = message) },
    chat(message) {
      if (message.target !== target) input = message.draft
      ;({ target, rows: told, pending, first = 0 } = message)
    },
    rows({ at, rows: rest }) { told = [...told.slice(0, at), ...rest] },
    older(message) { ({ first } = message); told = [...message.rows, ...told] },
    whole({ id, row }) { told = told.map(old => old.id === id ? { ...row, cut: false } : old) },
    pending(message) { ({ pending } = message) },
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
      const busy = agents.find(agent => agent.target === target)?.busy
      const agent = agents.find(({ node, name }) => words.every(word => `${node} ${name}`.includes(word)))
      const short = words.includes('Shortened') && told.find(({ cut }) => cut)
      if (words.includes('older') && first) said.push({ t: 'older', target })
      else if (short) said.push({ t: 'whole', target, id: short.id })
      else if (agent) said.push({ t: 'show', target: agent.target })
      else if (words.includes('Dismiss')) said.push({ t: 'dismiss', target, id: pending.find(({ id, state }) => id && state !== 'sending').id })
      else if (words.includes('Talk')) said.push({ t: 'companion', target })
      else if (busy && words.includes('Stop')) said.push({ t: 'stop', target })
      else throw new Error(`Nothing is labelled ${words.join(' ')}`)
    },
    async write(text) { input += text; said.push({ t: 'draft', target, text: input }) },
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
      said.push({ t: 'show', target: agents[(at + step + agents.length) % agents.length].target })
    },
    screen: async () => ({ readable: rows().filter(Boolean), laid: rows().filter(Boolean) }),
    async close() {},
  }
}
