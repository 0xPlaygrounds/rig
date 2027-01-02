// node person.js
// The tabs of a person without a browser, for a test in another language that has
// them type and lose their network: one JSON value per line each way. What counts
// boxes and numbers is what the tab has, tab/stream.js and ui/boxes.js.
import { createInterface } from 'node:readline'
import { Stream } from './tab/stream.js'
import { boxes } from './ui/boxes.js'

function open(name) {
  let now = 0
  const stream = new Stream(name)
  const box = boxes(() => ({}), action => stream.did(action, now))
  let [agents, rows, pending] = [[], [], []]
  const hear = {
    world(message) { ({ agents } = message) },
    drafts(message) { box.drafts(message.drafts) },
    // The box of who is in sight is there at once, as in the page.
    chat(message) { if (box.isOf(message.target)) { box.of(box.target); ({ rows, pending } = message) } },
    rows({ target, at, rows: more }) { if (target === box.target) rows = [...rows.slice(0, at), ...more] },
    pending(message) { if (message.target === box.target) ({ pending } = message) },
  }
  const acts = {
    tell({ messages }) { for (const message of messages) hear[message.t]?.(message) },
    /** Resolves to for whom it was typed. */
    type({ text }) { if (box.target === null) return null; box.of(box.target).value += text; box.typed(box.target); return box.target },
    choose({ target }) { if (box.choose(target)) { box.of(target); [rows, pending] = [[], []] } },
    enter() { return box.target !== null && box.enter(box.target) },
    press({ t, id }) { if (t !== 'dismiss' || !stream.takesBack(id)) stream.did({ t, target: box.target, id }, now) },
    batch({ most }) { return stream.batch(now, most) },
    taken({ number }) { stream.taken(number) },
    look() {
      const held = stream.held.filter(({ action }) => action.t === 'prompt').map(({ action: { target, text } }) => ({ target, text }))
      const mine = stream.messages(box.target).filter(({ id }) => pending.every(one => one.id !== id))
      return { target: box.target, agents: agents.map(({ target, name, state }) => ({ target, name, state })), boxes: Object.fromEntries([...box.all].map(([whose, { value }]) => [whose, value])), held, waits: stream.held.length, rows: rows.map(({ id }) => id), pending, mine }
    },
  }
  return said => { ({ now } = said); return acts[said.do](said) ?? null }
}
const tabs = new Map()
for await (const line of createInterface({ input: process.stdin })) {
  const said = JSON.parse(line)
  let answer
  try {
    if (!tabs.has(said.tab)) tabs.set(said.tab, open(said.tab))
    answer = { value: tabs.get(said.tab)(said) }
  } catch (error) { answer = { error: error.stack } }
  process.stdout.write(`${JSON.stringify(answer)}\n`)
}
