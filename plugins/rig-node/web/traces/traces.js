// What the page that is shipped does besides, for its tests. A version of an
// agent's own may do without.
import { LAPTOP, SERVER, agent, agents, chat, drafts, gone, prompt, tell, text, user, world } from './trial.js'

const type = (target, text) => [{ write: text }, { enter: true }, { sent: [prompt(target, text)] }]

export const traces = {
  turn: [
    tell(world, chat(LAPTOP, [user('hello'), { kind: 'notice', text: 'hm', id: 'n' }, { kind: 'tool', id: 't', text: '$output', call: { tool: 'read', arguments: '{}', status: 'done' } }, text('$answer')])),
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
    tell({ ...world, agents: [agents[0], agent(SERVER, 'den', { busy: true, status: 'working', turn: 'run 4' })] }),
    { press: ['Stop'] },
    { sent: [{ t: 'stop', target: SERVER, turn: 'run 4' }] },
  ],
  // Who talks to nobody in particular is not told that this one cannot be reached.
  picked: [
    tell({ ...world, companion: null }, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' }, { hides: 'cannot be reached' },
    tell({ ...world, companion: 'k9' }),
    { shows: 'cannot be reached' },
    tell(world),
    { hides: 'cannot be reached' }, { sent: [] },
  ],
  // The link goes in the middle of a turn. The client says so and repeats nothing.
  away: [
    tell(world, chat(SERVER, [text('$before')])),
    ...type(SERVER, '$asked'),
    tell({ ...world, nodes: gone },
      { t: 'pending', pending: [{ text: '$asked', state: 'unknown', why: '$maybe' }] }),
    { shows: '$gone' }, { shows: '$maybe' }, { once: '$asked' }, { sent: [] },
    tell(world, chat(SERVER, [text('$before'), user('$asked'), text('$result')])),
    { once: '$asked' }, { once: '$result' }, { hides: '$gone' }, { hides: '$maybe' }, { sent: [] },
  ],
  // The machine is taken out while it is in sight. Nothing that was read stays, and what was typed does.
  out: [
    tell(world, chat(SERVER, [text('$before')])),
    { shows: '$before' },
    { write: '$half' },
    tell({ ...world, agents: [agents[0], agent(SERVER, 'not paired', { state: 'Unknown', status: 'no longer there' })] }, chat(SERVER, [])),
    { hides: '$before' }, { box: '$half' }, { sent: [] },
  ],
  // Words that no turn answered come back in a note, whole and with their lines.
  note: [
    tell(world, chat(SERVER, [{ kind: 'notice', id: 'n', cut: true, text: 'Not answered: $why. You wrote: $first\n  $second' }])),
    { shows: '$first\n  $second' }, { shows: 'Shortened' },
    { press: ['Shortened'] }, { sent: [{ t: 'whole', target: SERVER, id: 'n' }] },
    tell({ t: 'whole', target: SERVER, id: 'n', row: { kind: 'notice', id: 'n', text: 'Not answered: $why. You wrote: $first\n  $second\n$third' } }),
    { once: '$second\n$third' }, { hides: 'Shortened' }, { sent: [] },
  ],
  // What did not arrive, or may not have, says so, and it is the person who decides.
  dismiss: [
    tell(world, chat(SERVER, [], { pending: [{ id: '1', text: '$lost', state: 'unknown', why: '$maybe', sends: true }, { id: '2', text: '$next', state: 'waits', why: '$behind', sends: false }, { id: '3', text: '$way', state: 'sending', why: null, sends: false }] })),
    { shows: '$lost' }, { shows: '$maybe' }, { shows: '$behind' }, { shows: '$way' },
    { press: ['Send again'] },
    { sent: [{ t: 'again', target: SERVER, id: '1' }] },
    { press: ['Dismiss'] },
    { sent: [{ t: 'dismiss', target: SERVER, id: '1' }] },
  ],
  // Once another agent is chosen, all that is typed and pressed is for that one.
  chosen: [
    tell(world, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' }, { press: ['den', 'main'] }, { write: '$quick' }, { enter: true },
    { sent: [{ t: 'show', target: SERVER }, prompt(SERVER, '$quick')] }, { box: '' },
  ],
  // What Rig still says of the one before changes nothing in sight.
  behind: [
    tell(world, chat(LAPTOP, [text('$laptop')])),
    { shows: '$laptop' }, { press: ['den', 'main'] }, { sent: [{ t: 'show', target: SERVER }] }, { write: '$typed' },
    tell(chat(LAPTOP, [text('$late')]), { t: 'rows', target: LAPTOP, at: 0, rows: [text('$stray')] }, { t: 'pending', target: LAPTOP, pending: [{ text: '$other', state: 'sending', why: null }] }),
    { hides: '$late' }, { hides: '$stray' }, { hides: '$other' }, { box: '$typed' },
    tell(chat(SERVER, [text('$server')])),
    { shows: '$server' }, { box: '$typed' }, { sent: [] },
  ],
  // Each agent has its own words, wherever one was meanwhile.
  apart: [
    tell(world, drafts({ [SERVER]: '$older' }), chat(LAPTOP, [text('$laptop')])),
    { box: '' }, { write: '$here' },
    { press: ['den', 'main'] }, { box: '$older' }, { write: '$more' }, { drafted: { target: SERVER, text: '$older$more' } },
    { press: ['burrow', 'main'] }, { box: '$here' },
    { press: ['den', 'main'] }, { box: '$older$more' }, { enter: true }, { box: '' },
    { press: ['burrow', 'main'] }, { box: '$here' },
    { sent: [SERVER, LAPTOP, SERVER].map(target => ({ t: 'show', target })).concat(prompt(SERVER, '$older$more'), { t: 'show', target: LAPTOP }) },
  ],
  // Rig began anew and shows nobody yet.
  anew: [
    tell(world, chat(SERVER, [text('$before')])),
    { shows: '$before' }, { write: '$half' },
    tell({ ...world, agents: [] }, chat(null, [])),
    { box: '$half' }, { write: '$more' },
    tell(world, drafts({ [SERVER]: '$half' }), chat(SERVER, [text('$before')])),
    { box: '$half$more' }, { enter: true }, { sent: [prompt(SERVER, '$half$more')] },
  ],
  draft: [
    tell(world, chat(SERVER, [text('$before')])),
    { write: '$half' },
    { drafted: { target: SERVER, text: '$half' } },
    tell(chat(SERVER, [text('$before'), text('$more')])), // told before the draft arrived
    { shows: '$more' }, { box: '$half' },
    { press: ['burrow', 'main'] }, { sent: [{ t: 'show', target: LAPTOP }] },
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
