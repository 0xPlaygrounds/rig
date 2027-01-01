// Two made-up nodes that answer as the protocol says, with the faults of a
// real link. `ledger` is what they did, kept apart from what they say.
const place = ({ node, session, agent }) => `${node}/${session}/${agent}`

export function fakeNodes(targets) {
  const logs = new Map(targets.map(target => [place(target), { events: [], done: new Map() }]))
  const ledger = []
  const add = (target, kind, text) => { const { events } = logs.get(place(target)); events.push({ seq: events.length + 1, kind, text }) }
  const faults = { down: false, loseNextReply: false, holdNextRead: null, nextReply: null, refuseNext: null, unsent: false }
  return {
    ledger, faults, add,
    async call(target, op) {
      if (faults.down) throw new Error('down')
      const size = Buffer.byteLength(JSON.stringify({ target, op }))
      if (faults.unsent || size > 65_536) throw Object.assign(new Error('not sent'), { unsent: true })
      const log = logs.get(place(target))
      const through = () => log.events.length
      const [[kind, { id, text, after }]] = Object.entries(op)
      let reply
      if (kind === 'Read') {
        const events = log.events.slice(after ?? 0)
        reply = after === null ? { Snapshot: { through: through(), events, plugins: [] } } : after > through() ? { Rejected: 'Stale' } : { Delta: { through: through(), events } }
        if (faults.nextReply) [reply, faults.nextReply] = [faults.nextReply, null]
        if (faults.holdNextRead) { const held = faults.holdNextRead; faults.holdNextRead = null; await held }
      } else {
        if (faults.refuseNext) { const why = faults.refuseNext; faults.refuseNext = null; return { Rejected: why } }
        const same = JSON.stringify(op)
        const before = log.done.get(id)
        if (before && before.same !== same) return { Rejected: 'Conflict' }
        if (!before) {
          const last = log.events.findLast(({ kind }) => ['prompt', 'answer', 'cancelled', 'failed'].includes(kind))
          if (kind === 'Submit' && last?.kind === 'prompt') return { Rejected: 'Busy' }
          ledger.push({ at: place(target), kind, text })
          if (kind === 'Submit') add(target, 'prompt', text)
          else add(target, 'cancelled', '')
          log.done.set(id, { same, reply: { Accepted: { through: through() } } })
        }
        reply = log.done.get(id).reply // the first receipt, however often it is asked for
        if (faults.loseNextReply) { faults.loseNextReply = false; throw new Error('lost') }
      }
      return JSON.parse(JSON.stringify(reply)) // as it would come over a link
    },
  }
}
