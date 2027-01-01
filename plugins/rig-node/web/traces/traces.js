// What every client is played, whatever draws it. All of it is made up. Two
// nodes have an agent of the same name, as real ones will.
const [LAPTOP, SERVER] = ['k1', 'k2'] // opaque to a client: it can only hand them back
const nodes = [{ name: 'burrow', why: null }, { name: 'den', why: null }]
const agent = (target, node, more) => ({ target, node, name: 'main', status: 'idle', busy: false, ...more })
const agents = [agent(LAPTOP, 'burrow'), agent(SERVER, 'den')]
const world = { t: 'world', nodes, agents, companion: LAPTOP }
const user = text => ({ kind: 'user', text })
const text = text => ({ kind: 'agent', text })
const chat = (target, rows, more) => ({ t: 'chat', target, draft: '', rows, pending: [], ...more })
const tell = (...tell) => ({ tell })
const prompt = (target, text) => ({ t: 'prompt', target, text })
const type = (target, text) => [{ write: text }, { enter: true }, { sent: [prompt(target, text)] }]

export const traces = {
  turn: [
    tell(world, chat(LAPTOP, [user('hello'), { kind: 'notice', text: 'hm' }, { kind: 'tool', text: '$output', call: { tool: 'read', arguments: '{}', status: 'done' } }, text('$answer')])),
    { shows: '$answer' },
    ...type(LAPTOP, '$asked'),
    { box: '' },
    tell({ t: 'pending', pending: [{ text: '$asked', state: 'sending', why: null }] }),
    { once: '$asked' },
    tell({ t: 'pending', pending: [] }, { t: 'rows', at: 4, rows: [user('$asked')] }),
    { once: '$asked' },
    // A reply grows as one row, each time told whole.
    tell({ t: 'rows', at: 5, rows: [{ ...text('$early'), id: 'live' }] }),
    { once: '$early' },
    tell({ t: 'rows', at: 5, rows: [{ ...text('$early and $strea'), id: 'live' }] }),
    tell({ t: 'rows', at: 5, rows: [{ ...text('$early and $streamed'), id: 'live' }] }),
    { once: '$early' }, { once: '$streamed' },
    tell({ t: 'rows', at: 5, rows: [{ ...text('$final'), id: 'r5' }] }),
    { once: '$final' }, { hides: '$early' }, { sent: [] },
  ],
  // Chat and companion are two choices. Nothing typed may follow the old one.
  switch: [
    tell(world, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' },
    { press: ['den', 'main'] },
    { sent: [{ t: 'show', target: SERVER }] },
    tell(chat(SERVER, [text('$server')])),
    { shows: '$server' }, { hides: '$laptop' },
    ...type(SERVER, '$first'),
    tell({ ...world, companion: SERVER }),
    tell({ ...world, companion: LAPTOP }),
    { shows: '$server' }, { sent: [] },
    { press: ['Talk'] },
    { sent: [{ t: 'companion', target: SERVER }] },
    ...type(SERVER, '$second'),
    tell({ ...world, agents: [agents[0], agent(SERVER, 'den', { busy: true, status: 'working' })] }),
    { press: ['Stop'] },
    { sent: [{ t: 'stop', target: SERVER }] },
  ],
  // The link goes in the middle of a turn. The client says so and repeats nothing.
  away: [
    tell(world, chat(SERVER, [text('$before')])),
    ...type(SERVER, '$asked'),
    tell({ ...world, nodes: [nodes[0], { name: 'den', why: '$gone' }] },
      { t: 'pending', pending: [{ text: '$asked', state: 'unknown', why: '$maybe' }] }),
    { shows: '$gone' }, { shows: '$maybe' }, { once: '$asked' }, { sent: [] },
    tell(world, chat(SERVER, [text('$before'), user('$asked'), text('$result')])),
    { once: '$asked' }, { once: '$result' }, { hides: '$gone' }, { hides: '$maybe' }, { sent: [] },
  ],
  // A client that replaced another is told all there is, and the draft with it.
  replaced: [
    tell(world, chat(SERVER, [text('$before')], { draft: '$half', pending: [{ text: '$asked', state: 'sending', why: null }] })),
    { shows: '$before' }, { shows: '$asked' }, { box: '$half' }, { sent: [] },
    { enter: true },
    { sent: [prompt(SERVER, '$half')] },
  ],
  draft: [
    tell(world, chat(SERVER, [text('$before')])),
    { write: '$half' },
    { drafted: { target: SERVER, text: '$half' } },
    tell(chat(SERVER, [text('$before'), text('$more')])), // told before the draft arrived
    { shows: '$more' }, { box: '$half' },
    tell(chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' }, { box: '' }, { sent: [] },
  ],
  // Words of a model are words, and the newest are in sight.
  words: [
    tell(world, chat(SERVER, [...Array.from({ length: 300 }, (_, i) => text(`line ${i}`)), text('<b>$bold</b> <img src=x onerror="document.body.remove()">')])),
    { shows: '<b>$bold</b>' },
    tell({ t: 'rows', at: 300, rows: [text('$instead')] }),
    { once: '$instead' }, { hides: '$bold' }, { sent: [] },
  ],
}

/** What the shipped page also does. An edit may do without. */
export const shortcuts = {
  // While an agent works, what is typed can wait for the end of its turn.
  later: [
    tell({ ...world, agents: [{ ...agents[0], busy: true, status: 'working' }, agents[1]] }, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' }, { write: '$next' }, { key: 'Tab' },
    { sent: [{ ...prompt(LAPTOP, '$next'), queue: true }] }, { box: '' },
  ],
  keys: [
    tell({ ...world, agents: [...agents, agent('k3', 'sett')] }, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' },
    { key: 'Alt+ArrowDown' }, { sent: [{ t: 'show', target: SERVER }] },
    tell(chat(SERVER, [text('$server')])),
    { shows: '$server' },
    { key: 'Alt+ArrowUp' }, { sent: [{ t: 'show', target: LAPTOP }] },
  ],
  // A long chat begins with its newest rows. Older ones come when asked for.
  older: [
    tell(world, chat(LAPTOP, [{ ...text('$newer'), id: 'r2' }, { ...text('$newest'), id: 'r3' }], { first: 2 })),
    { shows: '$newest' }, { shows: '2 older messages' },
    { press: ['older'] },
    { sent: [{ t: 'older', target: LAPTOP }] },
    tell({ t: 'older', target: LAPTOP, first: 0, rows: [{ ...user('$oldest'), id: 'r0' }, { ...text('$old and more'), id: 'r1' }] }),
    { once: '$oldest' }, { once: '$old and' }, { once: '$newest' }, { hides: 'older messages' },
    tell({ t: 'rows', at: 3, rows: [{ ...text('$changed'), id: 'r3' }] }),
    { once: '$changed' }, { once: '$newer' }, { hides: '$newest' }, { sent: [] },
  ],
  // A text that was shortened says so, and all of it is there for who wants it.
  cut: [
    tell(world, chat(LAPTOP, [{ ...text('$begin, 90 characters are missing, $end'), id: 'r0', cut: true }, { ...text('$after'), id: 'r1' }])),
    { shows: '$begin' }, { shows: 'Shortened' },
    { press: ['Shortened'] },
    { sent: [{ t: 'whole', target: LAPTOP, id: 'r0' }] },
    tell({ t: 'whole', target: LAPTOP, id: 'r0', row: { ...text('$begin $middle $end'), id: 'r0' } }),
    { once: '$middle' }, { once: '$after' }, { hides: 'Shortened' }, { sent: [] },
  ],
}
