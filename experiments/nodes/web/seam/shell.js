// The trusted half: turns the node protocol (rig-nodes-transport at ea4f9fd7b)
// into what the page is told, and what the page asks into requests. It knows
// no engine and no network. `call(target, op)` resolves to a Reply, or rejects
// when the link is lost. It rejects with `unsent: true` only if nothing of it left. A native shell does the same in its own language.
//
//   grants   [{ target: { node, session, agent }, node, name, write }]
//   greet()  tells a new page everything      asked(action)  does what it asks
//   show(key)  read()  resume() after a lost link
/** The link's limit for a whole request as JSON, in bytes: target, ID, escapes and all. */
const LONGEST = 64 * 1024
const size = request => new TextEncoder().encode(JSON.stringify(request)).length
const submission = ({ target: { node, session, agent } }, { id, text }) => ({ target: { node, session, agent }, op: { Submit: { id, text } } })
const ENDS = ['answer', 'cancelled', 'failed', 'uncertain']
const SHAPES = { prompt: ['target', 'text'], draft: ['target', 'text'], show: ['target'], stop: ['target'], place: ['target', 'at'] }
const WHY = { Denied: 'not allowed', Conflict: 'already used for something else', Stale: 'out of date', Busy: 'the agent is busy', Missing: 'no longer there', Invalid: 'not understood', Uncertain: 'it may have happened', Unsent: 'not sent' }

/** JSON rounds a larger number without a word, and two cursors become one. */
const cursor = value => {
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`${value} is no cursor this client can keep`)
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

export function openShell({ grants, call, tell, newId }) {
  const views = new Map(grants.map((grant, i) => [`k${i + 1}`, { ...grant, at: 0, known: false, epoch: 0, events: [], items: [], running: new Map(), draft: '', place: '', pending: [], why: null }]))
  let shown = null
  /** Counts selections, so that an answer to an earlier one is known. */
  let generation = 0
  let companion = null

  /** The prompt that has no end yet, or undefined. */
  const turn = ({ events }) => {
    const last = events.findLast(({ kind }) => kind === 'prompt' || ENDS.includes(kind))
    return last?.kind === 'prompt' ? last : undefined
  }
  /** Only the agent shown is read, so of the others this says when it was so. */
  const status = (key, view) => {
    if (!view.known) return 'not read yet'
    const from = view.events.findLastIndex(({ kind }) => kind === 'prompt' || ENDS.includes(kind))
    const rest = view.events.slice(from + 1)
    const waits = rest.some(({ kind, text }) => kind === 'approval' && !rest.some(other => other.kind === 'approved' && other.text === fields(text).pending))
    const now = view.events[from]?.kind === 'uncertain' ? 'not known how it ended' : waits ? 'waits for approval' : view.running.size ? `runs ${view.items[[...view.running.values()].at(-1)].name}` : turn(view) ? 'working' : 'idle'
    return key === shown && view.why === null ? now : `${now} when last read`
  }
  const world = () => {
    const nodes = new Map()
    for (const { node, why } of views.values()) nodes.set(node, nodes.get(node) ?? why)
    const agents = [...views].map(([target, view]) => ({ target, node: view.node, name: view.name, status: status(target, view), busy: turn(view) !== undefined }))
    return { t: 'world', nodes: [...nodes].map(([name, why]) => ({ name, why })), agents, companion }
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
    await read()
  }

  async function read(again = true) {
    const view = views.get(shown)
    if (!view) return
    // The cursor alone is not enough: it is null again each time a view is read anew.
    const [from, epoch, after] = [generation, view.epoch, view.known ? view.at : null]
    const current = () => from === generation && epoch === view.epoch
    const anew = () => { view.known = false; view.epoch++; return read(false) }
    let reply
    try { reply = await call(view.target, { Read: { after } }) } catch {
      if (current()) { view.why = 'not reachable'; tell([world()]) }
      return
    }
    // Of another selection, or overtaken by another read: what is shown is newer.
    if (!current()) return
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
      Object.assign(view, { at: through, known: true, epoch: view.epoch + 1, why: null })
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
    show, read,
    /** Everything a new page is told. */
    all: () => [world(), chat()],
    greet() { tell([world(), chat()]) },
    follow(key) { companion = key; tell([world()]) },
    async resume() {
      await Promise.all([...views.values()].map(async view => {
        // One still on its way may be about to be lost.
        await Promise.all(view.pending.map(({ sending }) => sending))
        await Promise.all(view.pending.filter(({ state, lost }) => state === 'unknown' && lost).map(entry => submit(view, entry)))
      }))
      await read()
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
