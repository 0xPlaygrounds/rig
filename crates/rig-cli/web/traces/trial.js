// What a version of the page is tried with in the tab before it is offered. It
// is short and always the same: what Rig says is there, what the person says
// goes once and to the agent in sight, nothing is said unasked, and no draft is
// lost. traces.js has the rest, for the page as it is shipped.
//
// All of it is made up. Two nodes have an agent of the same name, as real ones will.
export const [LAPTOP, SERVER] = ['k1', 'k2'] // opaque to a client: it can only hand them back
const nodes = [{ name: 'burrow', why: null }, { name: 'den', why: null }]
export const agent = (target, node, more) => ({ target, node, name: 'main', status: 'idle', state: 'Idle', busy: false, ...more })
export const agents = [agent(LAPTOP, 'burrow'), agent(SERVER, 'den')]
export const world = { t: 'world', nodes, agents, companion: LAPTOP }
export const gone = [nodes[0], { name: 'den', why: '$gone' }]
let rows = 0
const row = kind => text => ({ kind, text, id: `row ${++rows}` })
export const [user, text] = [row('user'), row('agent')]
export const chat = (target, rows, more) => ({ t: 'chat', target, place: '', first: 0, rows, pending: [], ...more })
export const drafts = drafts => ({ t: 'drafts', drafts })
export const tell = (...tell) => ({ tell })
export const prompt = (target, text) => ({ t: 'prompt', target, text })

const server = text('<b>$server</b>')
export const trial = {
  turn: [
    tell(world, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' },
    { press: ['den', 'main'] },
    { sent: [{ t: 'show', target: SERVER }] },
    tell(chat(SERVER, [server])),
    { shows: '<b>$server</b>' }, { hides: '$laptop' },
    { write: '$half' },
    tell(chat(SERVER, [server, text('$more')])), // told before the draft arrived
    { shows: '$more' }, { box: '$half' },
    { enter: true },
    { sent: [prompt(SERVER, '$half')] }, { box: '' },
    // The link goes in the middle of a turn. The page says so and repeats nothing.
    tell({ ...world, nodes: gone, agents: [agents[0], agent(SERVER, 'den', { status: 'working', state: 'Working', busy: true, turn: 'run 4' })] },
      { t: 'pending', pending: [{ text: '$half', state: 'unknown', why: '$maybe' }] }),
    { shows: '$gone' }, { shows: '$maybe' },
    { press: ['Stop'] },
    { sent: [{ t: 'stop', target: SERVER, turn: 'run 4' }] },
    tell(world, { t: 'pending', pending: [] }, { t: 'rows', at: 1, rows: [user('$half'), text('$result')] }),
    { once: '$result' }, { hides: '$more' }, { sent: [] },
  ],
  // A page that follows another is told all there is, and the draft with it.
  after: [
    tell(world, drafts({ [SERVER]: '$half' }), chat(SERVER, [text('$before')], { pending: [{ text: '$asked', state: 'sending', why: null }] })),
    { shows: '$before' }, { shows: '$asked' }, { box: '$half' }, { sent: [] },
    { enter: true },
    { sent: [prompt(SERVER, '$half')] },
  ],
}
