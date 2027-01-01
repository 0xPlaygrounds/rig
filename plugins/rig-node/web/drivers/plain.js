// A client without an engine, written apart from ui/. If it passes, a trace
// asks for nothing that only a browser has, and a native one can take its place.
export async function open() {
  let agents = [], nodes = [], target = null, items = [], pending = [], live = '', input = '', notices = []
  const said = []
  let first = 0
  const cut = item => item.cut ? [`${item.text} Shortened. Show all of it`] : []
  const rows = () => [
    ...agents.map(({ node, name, status }) => `${node} ${name}, ${status}`), ...nodes.map(({ why }) => why ?? ''),
    ...first ? [`${first} older messages`] : [], ...items.flatMap(cut), ...items.filter(item => !item.cut).map(item => item.text ?? `${item.status ?? 'done'} ${item.status === 'uncertain' ? 'not known whether this happened' : ''} ${item.name} ${item.output}`), live, ...pending.map(({ text, state, why }) => `${state}${why ? ` (${why})` : ''}: ${text}`), ...notices,
  ]
  const hear = {
    world(message) { ({ agents, nodes } = message) },
    chat(message) {
      if (message.target !== target) input = message.draft
      ;({ target, items, pending, first = 0 } = message)
      live = ''
    },
    items({ at, items: rest }) { items = [...items.slice(0, at), ...rest] },
    older(message) { ({ first } = message); items = [...message.items, ...items] },
    whole({ id, item }) { items = items.map(old => old.id === id ? { ...item, cut: false } : old) },
    live({ fresh, text }) { live = (fresh ? '' : live) + text },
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
      const short = words.includes('Shortened') && items.find(({ cut }) => cut)
      if (words.includes('older') && first) said.push({ t: 'older', target })
      else if (short) said.push({ t: 'whole', target, id: short.id })
      else if (agent) said.push({ t: 'show', target: agent.target })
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
      const at = agents.findIndex(agent => agent.target === target)
      const step = { 'Alt+ArrowUp': -1, 'Alt+ArrowDown': 1 }[chord]
      said.push({ t: 'show', target: agents[(at + step + agents.length) % agents.length].target })
    },
    screen: async () => ({ readable: rows().filter(Boolean), laid: rows().filter(Boolean) }),
    async close() {},
  }
}
