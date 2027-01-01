// Made-up nodes that answer as the protocol says, with the faults of a real
// link. `ledger` is what they did, kept apart from what they say. `asked` is
// every question for news, and `most` how many a session had at once.
const place = ({ node, session, agent }) => `${node}/${session}/${agent}`
const ENDS = { answer: 'Done', cancelled: 'Stopped', failed: 'Failed', uncertain: 'Uncertain' }

export function fakeNodes(targets, { rows: most = 64 } = {}) {
  const logs = new Map()
  const ledger = []
  const asked = []
  const under = new Map()
  /** Counts changes, so that a list can say what is new since another. */
  let version = 1
  let members = 1
  const join = target => { logs.set(place(target), { target, events: [], done: new Map(), version: ++version }); members = version }
  targets.forEach(join)
  const add = (target, kind, text) => {
    const log = logs.get(place(target))
    log.events.push({ seq: log.events.length + 1, kind, text })
    log.version = ++version
  }
  const faults = { down: false, loseNextReply: false, holdNextRead: null, nextReply: null, refuseNext: null, unsent: false, busy: 0, noStatus: false }
  const nodes = { ledger, asked, faults, add, join, most: 0, leave(target) { logs.delete(place(target)); members = ++version } }

  /** Counts how many questions a session has at once. */
  async function counted(kind, { node, session, agent }, work) {
    const key = `${node}/${session}`
    asked.push({ kind, agent, at: performance.now() })
    under.set(key, (under.get(key) ?? 0) + 1)
    nodes.most = Math.max(nodes.most, under.get(key))
    try {
      await new Promise(setImmediate)
      if (faults.busy > 0) { faults.busy--; return { Rejected: 'Busy' } }
      return await work()
    } finally { under.set(key, under.get(key) - 1) }
  }

  function row({ target, events }) {
    const from = events.findLastIndex(({ kind }) => kind === 'prompt' || Object.hasOwn(ENDS, kind))
    const rest = events.slice(from + 1)
    const state = from < 0 ? 'Idle' : ENDS[events[from].kind] ?? (rest.filter(({ kind }) => kind === 'approval').length > rest.filter(({ kind }) => kind === 'approved').length ? 'Waiting' : 'Working')
    const last = rest.at(-1)
    const tool = state === 'Working' && last?.kind === 'started' ? JSON.parse(last.text).tool : null
    return { target, title: `title ${target.agent}`, state, through: events.length, changed_at_ms: 1798761600000 + events.length, tool }
  }

  const scans = new Map()
  nodes.status = request => counted('status', request, async () => {
    if (faults.down || faults.noStatus) throw new Error('down')
    const { node, session, since, continuation } = request
    const [id, from] = continuation?.split(':') ?? [`scan${scans.size}`, 0]
    if (!continuation) {
      const known = Number(since ?? 0)
      const reset = since === null || known < members
      const all = [...logs.values()].filter(({ target }) => target.node === node && target.session === session)
      scans.set(id, { reset, revision: String(version), rows: all.filter(log => reset || log.version > known).map(row) })
    }
    const { reset, revision, rows } = scans.get(id)
    const end = Number(from) + most
    return JSON.parse(JSON.stringify({ Page: { rows: rows.slice(Number(from), end), revision, reset, next: end < rows.length ? `${id}:${end}` : null } }))
  })

  nodes.call = async (target, op) => {
    if (faults.down) throw new Error('down')
    const size = Buffer.byteLength(JSON.stringify({ target, op }))
    if (faults.unsent || size > 65_536) throw Object.assign(new Error('not sent'), { unsent: true })
    const log = logs.get(place(target))
    const through = () => log.events.length
    const [[kind, { id, text, after }]] = Object.entries(op)
    if (kind === 'Read') {
      const reply = await counted('read', target, async () => {
        const events = log.events.slice(after ?? 0)
        let reply = after === null ? { Snapshot: { through: through(), events, plugins: [] } } : after > through() ? { Rejected: 'Stale' } : { Delta: { through: through(), events } }
        if (faults.nextReply) [reply, faults.nextReply] = [faults.nextReply, null]
        if (faults.holdNextRead) { const held = faults.holdNextRead; faults.holdNextRead = null; await held }
        return reply
      })
      return JSON.parse(JSON.stringify(reply)) // as it would come over a link
    }
    if (faults.refuseNext) { const why = faults.refuseNext; faults.refuseNext = null; return { Rejected: why } }
    const same = JSON.stringify(op)
    const before = log.done.get(id)
    if (before && before.same !== same) return { Rejected: 'Conflict' }
    if (!before) {
      const last = log.events.findLast(({ kind }) => kind === 'prompt' || Object.hasOwn(ENDS, kind))
      if (kind === 'Submit' && last?.kind === 'prompt') return { Rejected: 'Busy' }
      ledger.push({ at: place(target), kind, text })
      if (kind === 'Submit') add(target, 'prompt', text)
      else add(target, 'cancelled', '')
      log.done.set(id, { same, reply: { Accepted: { through: through() } } })
    }
    if (faults.loseNextReply) { faults.loseNextReply = false; throw new Error('lost') }
    return JSON.parse(JSON.stringify(log.done.get(id).reply)) // the first receipt, however often it is asked for
  }
  return nodes
}
