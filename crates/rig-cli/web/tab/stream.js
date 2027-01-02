// What the person did that Rig has not taken yet, in order, and in memory alone. It
// has no clock and no network. Rig takes each number once, so all of it can be said
// again until an answer comes.

const TYPED = new Set(['draft', 'place'])
/** What is wanted for a minute and no longer, so Rig is told how long ago it was. */
const SOON = new Set(['prompt', 'again'])

export class Stream {
  /** `name` is of this page alone. The first thing done has the number 1. */
  constructor(name) { Object.assign(this, { name, first: 1, held: [], said: 0 }) }
  /** Takes note of `action`, done at `now`. */
  did(action, now) {
    const last = this.held.findLastIndex(one => one.action.target === action.target)
    // Of what is typed the last is enough. Once it was said it has its number for good.
    if (TYPED.has(action.t) && last >= this.said && this.held[last].action.t === action.t) this.held.splice(last, 1)
    this.held.push({ action, now })
  }
  /** What to say to Rig at `now`: at most `most` things, or null. */
  batch(now, most = 16) {
    const these = this.held.slice(0, most)
    this.said = Math.max(this.said, these.length)
    return these.length ? { stream: this.name, first: this.first, did: these.map(({ action, now: then }) => SOON.has(action.t) ? { ...action, age: Math.max(0, now - then) } : action) } : null
  }
  /** Rig has all up to `number`. */
  taken(number) {
    const count = Math.max(0, number - this.first + 1)
    this.held.splice(0, count)
    this.first += count
    this.said = Math.max(0, this.said - count)
  }
  /** Whether there is more than what was typed last, which can wait a moment. */
  get presses() { return this.held.some(({ action }) => !TYPED.has(action.t)) }
  /** The messages to `target` that Rig has not taken: { id, text }. Rig gives them the same ids. */
  messages(target) { return this.held.flatMap(({ action }, at) => action.t === 'prompt' && action.target === target ? [{ id: `${this.name}-${this.first + at}`, text: action.text }] : []) }
  /** Takes the message `id` back, if it was never said. What was typed for it may have been, and the box is empty since. */
  takesBack(id) {
    const at = id?.startsWith(`${this.name}-`) ? Number(id.slice(this.name.length + 1)) - this.first : -1
    if (!(at >= this.said && at < this.held.length)) return false
    const { action: { target }, now } = this.held[at]
    this.held[at] = { action: { t: 'draft', target, text: '' }, now }
    return true
  }
}
