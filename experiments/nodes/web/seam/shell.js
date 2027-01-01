// The trusted half: turns the node protocol (rig-nodes-transport at ea4f9fd7b)
// into what the page is told, and what the page asks into requests. It knows
// no engine and no network. `call(target, op)` resolves to a Reply, or rejects
// when the link is lost. It rejects with `unsent: true` only if nothing of it left. A native shell does the same in its own language.
//
//   grants   [{ target: { node, session, agent }, node, name, write }]
//   greet()  tells a new page everything      asked(action)  does what it asks
//   show(key)  read()  resume() after a lost link  round()  run() rounds by itself
/** The link's limit for a whole request as JSON, in bytes: target, ID, escapes and all. */
const LONGEST = 64 * 1024
const size = request => new TextEncoder().encode(JSON.stringify(request)).length
const submission = ({ target: { node, session, agent } }, { id, text }) => ({ target: { node, session, agent }, op: { Submit: { id, text } } })
const ENDS = ['answer', 'cancelled', 'failed', 'uncertain']
const SHAPES = { prompt: ['target', 'text'], draft: ['target', 'text'], show: ['target'], stop: ['target'], place: ['target', 'at'] }
const WHY = { Denied: 'not allowed', Conflict: 'already used for something else', Stale: 'out of date', Busy: 'the agent is busy', Missing: 'no longer there', Invalid: 'not understood', Uncertain: 'it may have happened', Unsent: 'not sent' }

/** JSON rounds a larger number without a word, and two cursors become one. */
const cursor = value => {
  if (!Number.isSafeInteger(value) || value < 0) throw Object.assign(new Error(`${value} is no cursor this client can keep`), { ours: true })
  return value
}

/** The object `text` holds, or an empty one: a plugin had a part in it. */
const fields = text => { try { return Object(JSON.parse(text)) } catch { return {} } }

/** How an event is shown. What is not known here is said to be so, and nothing follows from it. */
const draw = {
  prompt: text => ({ k: 'user', text }),
  answer: text => ({ k: 'text', text }),
  approval: text => ({ k: 'thought', text: `asked for approval: ${fields(text).title ?? 'it does not say what for'}` }),
  approved: () => ({ k: 'thought', text: 'approval received' }), // which is no proof that anything ran
  cancelling: () => ({ k: 'thought', text: 'asked to stop' }),
  cancelled: () => ({ k: 'thought', text: 'stopped' }),
  failed: text => ({ k: 'thought', text: `the turn failed${text && `: ${text}`}` }),
  uncertain: () => ({ k: 'thought', text: 'the session restarted, and not known how this turn ended' }),
  repaired: () => ({ k: 'thought', text: 'the last record was cut off when the session ended, and was dropped: nothing had acted on it' }),
}
const item = ({ kind, text }) => Object.hasOwn(draw, kind) ? draw[kind](text) : { k: 'thought', text: `not understood: ${kind} ${text}` }
const OVER = ['done', 'failed', 'refused', 'uncertain']

/** Adds an event to the rows of `view`, and returns the first that changed. A call is one row from its start to its end. */
function add({ items, running }, event) {
  let first = items.length
  if (event.kind === 'started' || event.kind === 'tool_result') {
    const { run, tool, arguments_json: exact, arguments: args, status, output } = fields(event.text)
    const over = event.kind === 'tool_result'
    const at = running.get(run) ?? first
    items[at] = { k: 'tool', name: String(tool), args: String(exact ?? JSON.stringify(args) ?? ''), status: !over ? 'running' : OVER.includes(status) ? status : 'unclear', output: over ? String(output ?? '') : null }
    if (over) running.delete(run)
    else running.set(run, at)
    return at
  }
  if (ENDS.includes(event.kind)) {
    // A turn that is over runs nothing, and what had no result by then never gets one.
    for (const at of running.values()) {
      items[at] = { ...items[at], status: 'uncertain' }
      first = Math.min(first, at)
    }
    running.clear()
  }
  items.push(item(event))
  return first
}

/** What the status of an agent is called. `old` is one that may have changed since. */
const STATES = { Idle: 'idle', Working: 'working', Done: 'done', Stopped: 'stopped', Waiting: 'waits for you', Uncertain: 'not known how it ended', Failed: 'failed' }
const stated = ({ state, tool }) => state === 'Working' && tool ? `runs ${tool}` : STATES[state] ?? `not understood: ${state}`
const place = ({ node, session, agent }) => JSON.stringify([node, session, agent])
/** How often a busy session is asked again before the next round has to do. */
const TRIES = 5
/** A list longer than this is no list. */
const PAGES = 64

/**
 * `status(request)`, where there is one, resolves to a StatusReply for all agents of a session. With it, a round
 * asks for that, and for the events of the agent shown only if it has new ones. Without it, it asks for those alone.
 */
export function openShell({ grants, call, status, tell, newId, random = Math.random }) {
  const views = new Map()
  /** By node and session: what is under way there. A window asks a session one thing at a time. */
  const lanes = new Map()
  let count = 0
  let shown = null
  /** Counts selections, so that an answer to an earlier one is known. */
  let generation = 0
  let companion = null

  const laneOf = ({ node, session }, name) => {
    const key = JSON.stringify([node, session])
    if (!lanes.has(key)) lanes.set(key, { node, session, name, revision: null, under: null, again: false, why: null })
    return lanes.get(key)
  }
  const join = ({ target, node, name, write = true }) => {
    const view = { target, name, write, lane: laneOf(target, node), row: null, gone: false, at: 0, known: false, events: [], items: [], running: new Map(), draft: '', place: '', pending: [], why: null }
    views.set(`k${++count}`, view)
    return view
  }
  grants.forEach(join)
  /** What was granted here. Of an agent that is only listed the owner says it, when asked. */
  const rights = new Map(grants.map(({ target, write = true }) => [place(target), write]))

  /** The prompt that has no end yet, or undefined. */
  const turn = ({ events }) => {
    const last = events.findLast(({ kind }) => kind === 'prompt' || ENDS.includes(kind))
    return last?.kind === 'prompt' ? last : undefined
  }
  /** What its events say of an agent, as a row of the list would. */
  const told = view => {
    const from = view.events.findLastIndex(({ kind }) => kind === 'prompt' || ENDS.includes(kind))
    const rest = view.events.slice(from + 1)
    const waits = rest.some(({ kind, text }) => kind === 'approval' && !rest.some(other => other.kind === 'approved' && other.text === fields(text).pending))
    const state = { uncertain: 'Uncertain', failed: 'Failed', answer: 'Done', cancelled: 'Stopped' }[view.events[from]?.kind]
    return { state: waits ? 'Waiting' : state ?? (turn(view) ? 'Working' : 'Idle'), tool: view.running.size ? view.items[[...view.running.values()].at(-1)].name : null }
  }
  const agent = ([key, view]) => {
    const { row, lane } = view
    // Whichever of the two knows more.
    const newest = row && (!view.known || row.through >= view.at) ? row : view.known ? told(view) : null
    const old = lane.why !== null || view.why !== null || !status && key !== shown
    const label = view.gone ? 'no longer there' : newest ? `${stated(newest)}${old ? ', not up to date' : ''}` : 'not read yet'
    return { target: key, node: lane.name, name: view.name, state: view.gone || !newest ? 'Unknown' : newest.state, old, status: label, busy: turn(view) !== undefined || newest?.state === 'Working' }
  }
  const world = () => {
    const nodes = new Map()
    for (const { name, why } of lanes.values()) nodes.set(name, nodes.get(name) ?? why)
    for (const { lane, why } of views.values()) nodes.set(lane.name, nodes.get(lane.name) ?? why)
    return { t: 'world', nodes: [...nodes].map(([name, why]) => ({ name, why })), agents: [...views].map(agent), companion }
  }
  const pending = view => view.pending.map(({ text, state, why }) => ({ text, state, why }))
  const chat = () => {
    const view = views.get(shown)
    return { t: 'chat', target: shown, draft: view?.draft ?? '', place: view?.place ?? '', items: [...view?.items ?? []], pending: view ? pending(view) : [] }
  }
  const tellPending = view => { if (views.get(shown) === view) tell([{ t: 'pending', pending: pending(view) }]) }

  async function show(key) {
    if (!views.has(key)) return
    shown = key
    generation++
    tell([chat(), world()])
    await refresh(views.get(key).lane)
  }

  /** A reply of a session, or null if it stayed busy. That is no news for a person: it is asked again after a while of its own. */
  async function patiently(ask) {
    for (let n = 0; n < TRIES; n++) {
      const reply = await ask()
      if (reply.Rejected !== 'Busy') return reply
      await new Promise(done => setTimeout(done, (20 << n) * (1 + random())))
    }
    return null
  }

  /** Brings a session up to date. While that is under way, more calls make one more round together. */
  function refresh(lane) {
    lane.again = true
    if (lane.under) return lane.under
    const rounds = async () => {
      while (lane.again) {
        lane.again = false
        if (status) await list(lane)
        const view = views.get(shown)
        if (view?.lane === lane && !view.gone && (!view.row || !view.known || view.row.through > view.at)) await read(view)
      }
    }
    // Who called after the last look and before this would wait for a round that is over.
    return lane.under = rounds().finally(() => { lane.under = null; return lane.again ? refresh(lane) : undefined })
  }
  const update = () => { const view = views.get(shown); return view ? refresh(view.lane) : undefined }

  /** Reads the status of every agent of a session, and takes it over once it is whole. */
  async function list(lane, again = true) {
    const rows = []
    let [revision, reset, next] = [null, false, null]
    try {
      for (let n = 0; n === 0 || next !== null; n++) {
        if (n === PAGES) throw Object.assign(new Error('its list of agents does not end'), { ours: true })
        const reply = await patiently(() => status({ node: lane.node, session: lane.session, since: lane.revision, continuation: next }))
        if (reply === null) return
        if (reply.Rejected === 'Stale' && again) { lane.revision = null; return await list(lane, false) }
        if (reply.Rejected) throw Object.assign(new Error(WHY[reply.Rejected] ?? 'refused'), { ours: true, denied: reply.Rejected === 'Denied' })
        const page = reply.Page
        // What one may see changed meanwhile, and this is the first page of a new list.
        if (revision !== null && page.revision !== revision && page.reset) rows.length = 0
        else if (revision !== null && page.revision !== revision) throw Object.assign(new Error('its list of agents changed while it was read'), { ours: true })
        for (const { target, through, changed_at_ms } of page.rows) { place(target); cursor(through); cursor(changed_at_ms) }
        rows.push(...page.rows)
        ;({ revision, next } = page)
        reset ||= page.reset
      }
    } catch (error) {
      lane.why = error.ours ? error.message : 'not reachable'
      if (error?.denied) { lane.revision = null; leave(view => view.lane === lane) }
      tell([world()])
      return
    }
    const here = new Map([...views.values()].filter(view => view.lane === lane).map(view => [place(view.target), view]))
    const listed = new Set(rows.map(({ target }) => place(target)))
    if (reset) leave(view => view.lane === lane && !listed.has(place(view.target)))
    for (const row of rows) {
      const view = here.get(place(row.target)) ?? join({ target: row.target, node: lane.name, write: rights.get(place(row.target)) })
      Object.assign(view, { row, name: row.title, gone: false })
    }
    const before = lane.why
    Object.assign(lane, { revision, why: null })
    if (rows.length || reset || before !== null) tell([world()])
  }

  /**
   * Takes agents off the list, and all that was read of them. One with words of the person's own stays and says that
   * it is gone. What may have reached it is not sent again: one that comes back need not be the same.
   */
  function leave(which) {
    for (const [key, view] of views) {
      if (!which(view)) continue
      if (key !== shown && !view.draft && !view.pending.length) { views.delete(key); continue }
      Object.assign(view, { gone: true, row: null, why: null, items: [], running: new Map(), known: false, at: 0, events: [] })
      for (const entry of view.pending) entry.lost = false
      if (key === shown) tell([chat()])
    }
  }

  async function read(view, again = true) {
    const [from, after] = [generation, view.known ? view.at : null]
    const anew = () => { view.known = false; return read(view, false) }
    let reply
    try { reply = await patiently(() => call(view.target, { Read: { after } })) } catch {
      if (from === generation) { view.why = 'not reachable'; tell([world()]) }
      return
    }
    // Of another selection: it is read anew when it is shown again. Or it is busy, and the next round has to do.
    if (from !== generation || reply === null) return
    const [[kind, body]] = Object.entries(reply)
    try {
      if (kind === 'Rejected') {
        if (body === 'Stale' && view.known && again) return await anew()
        throw new Error(WHY[body] ?? 'refused')
      }
      const through = cursor(body.through)
      for (const [i, { seq }] of body.events.entries()) {
        if (cursor(seq) > through || seq <= (i ? body.events[i - 1].seq : 0)) throw new Error('the events are out of order')
      }
      if (kind === 'Snapshot') Object.assign(view, { events: body.events, items: [], running: new Map() })
      else {
        const next = body.events.every(({ seq }, i) => seq === view.at + 1 + i) && through === view.at + body.events.length
        if (!next) {
          if (!again) throw new Error('events are missing')
          return await anew()
        }
        view.events = [...view.events, ...body.events]
      }
      const at = Math.min(view.items.length, ...body.events.map(event => add(view, event)))
      Object.assign(view, { at: through, known: true, why: null })
      // A prompt stays on its way until the events that hold it are here.
      view.pending = view.pending.filter(({ through }) => through === null || through > view.at)
      tell([kind === 'Snapshot' ? chat() : { t: 'items', at, items: view.items.slice(at) }, { t: 'pending', pending: pending(view) }, world()])
    } catch (error) {
      view.why = error.message
      tell([world()])
    }
  }

  /** The same ID each time, so the node does it once however often it is told. */
  async function send(view, entry) {
    Object.assign(entry, { state: 'sending', why: null })
    tellPending(view)
    try {
      const [[kind, body]] = Object.entries(await call(view.target, submission(view, entry).op))
      if (kind === 'Accepted') entry.through = cursor(body.through)
      // After a lost one, a refusal is of this try and says nothing of the first.
      else if (entry.lost) Object.assign(entry, { state: 'unknown', why: 'the link was lost' })
      else Object.assign(entry, { state: body === 'Uncertain' ? 'unknown' : 'refused', why: WHY[body] ?? 'refused', lost: false })
    } catch (error) {
      // Of a repeated one, an earlier try may have arrived all the same.
      if (error?.unsent === true && !entry.lost) Object.assign(entry, { state: 'refused', why: 'not sent' })
      else Object.assign(entry, { state: 'unknown', why: 'the link was lost', lost: true })
    }
    view.pending = view.pending.filter(({ through }) => through === null || through > view.at)
    tellPending(view)
  }
  const submit = (view, entry) => entry.sending = send(view, entry)

  return {
    show, read: update,
    /** Asks by itself from now on, and returns what ends that. No two windows keep the same time. */
    run(every = 1000) {
      let timer
      let on = true
      const round = async () => {
        try { await Promise.all([...lanes.values()].map(refresh)) } finally { if (on) timer = setTimeout(round, every * (.8 + .4 * random())) }
      }
      timer = setTimeout(round, every * random())
      return () => { on = false; clearTimeout(timer) }
    },
    /** One round of everything. */
    round: () => Promise.all([...lanes.values()].map(refresh)),
    /** Everything a new page is told. */
    all: () => [world(), chat()],
    greet() { tell([world(), chat()]) },
    shown: () => shown,
    draft: key => views.get(key)?.draft ?? '',
    follow(key) { companion = key; tell([world()]) },
    async resume() {
      await Promise.all([...views.values()].map(async view => {
        // One still on its way may be about to be lost.
        await Promise.all(view.pending.map(({ sending }) => sending))
        await Promise.all(view.pending.filter(({ state, lost }) => state === 'unknown' && lost).map(entry => submit(view, entry)))
      }))
      await update()
    },
    /** Does what a page asks, or returns false if it may not ask that. */
    async asked(action) {
      const shape = typeof action?.t === 'string' && Object.hasOwn(SHAPES, action.t) ? SHAPES[action.t] : null
      const view = views.get(action?.target)
      if (!shape || !view || Object.keys(action).length !== shape.length + 1 || !shape.every(key => typeof action[key] === 'string')) return false
      const { t, target, text } = action
      const refuse = why => {
        view.pending.push({ id: null, text: text ?? t, state: 'refused', why, through: null })
        tellPending(view)
        return false
      }
      // With the prompt, or a page that replaces this one would offer it again.
      if (t === 'prompt') view.draft = ''
      if (t === 'show') await show(target)
      else if (t === 'draft') view.draft = text
      // Words of the page's own, kept and given back. Nobody else reads them.
      else if (t === 'place') { if (action.at.length <= 100) view.place = action.at }
      else if (view.gone) return refuse('not sent, as the agent is no longer there')
      else if (!view.write) return refuse('you may only read here')
      else if (t === 'prompt') {
        view.pending = view.pending.filter(({ state }) => state !== 'refused') // read by now
        const entry = { id: newId(), text, state: 'sending', why: null, through: null, lost: false }
        if (!text.isWellFormed()) return refuse('not sent, as it holds half a character')
        if (size(submission(view, entry)) > LONGEST) return refuse('not sent, as it is too long')
        view.pending.push(entry)
        await submit(view, entry)
      } else if (t === 'stop') {
        const now = turn(view)
        if (!now) return true
        const reply = await call(view.target, { Cancel: { id: newId(), turn: String(now.seq) } }).catch(error => ({ Rejected: error?.unsent === true ? 'Unsent' : 'Uncertain' }))
        const why = reply.Rejected
        if (why) tell([{ t: 'notice', level: 'error', text: why === 'Uncertain' ? 'Not known whether it stopped' : `Not stopped: ${WHY[why] ?? 'refused'}` }])
      }
      return true
    },
  }
}
