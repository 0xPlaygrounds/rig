// node serve.js plain | chrome | servo | webkit
// The whole client for a test adapter in another language: one JSON value per
// line each way. The adapter is its network and its person, never its screen.
//
//   in   { id, do, ... }              screen | step | evidence | show { key } | resume
//                                     write { text } | enter | press { words } | offer { files } | goBack | close
//   in   { reply: n, value }          the Reply to call n, or { reply: n, lost: true }, or
//                                     { reply: n, unsent: true } if nothing of it left
//   out  { id, value } or { id, error }
//   out  { call: n, target, op }      a request for a node
//   out  { call: n, status }          one for the status of a session, if the first line has `status: true`
// The first line in is { grants, files, status }; without `files` it is the shipped page.
import { randomUUID } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { createInterface } from 'node:readline'
import { openClient } from './client.js'
import { engineOf } from './drivers/engine.js'
import { rehearse } from './seam/rehearse.js'
import { traces } from './traces/traces.js'

const engine = process.argv[2] ?? 'plain'
const open = await engineOf(engine)
const shipped = async () => Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))
const say = value => process.stdout.write(`${JSON.stringify(value)}\n`)

const waiting = new Map()
let calls = 0
const ask = what => new Promise((resolve, reject) => {
  waiting.set(++calls, { resolve, reject })
  say({ call: calls, ...what })
})
const call = (target, op) => ask({ target, op })

let client
const acts = {
  async start({ grants, files, status }) { client = await openClient({ grants, call, ...status ? { status: status => ask({ status }) } : {}, newId: randomUUID, open, files: files ?? await shipped(), rehearse: files => rehearse(open, files, traces, 1) }) },
  screen: () => client.screen(),
  step: () => client.step(),
  evidence: async () => client.evidence,
  show: ({ key }) => client.shell.show(key),
  resume: () => client.shell.resume(),
  write: ({ text }) => client.page().write(text),
  enter: () => client.page().enter(),
  press: ({ words }) => client.page().press(words),
  offer: ({ files }) => client.offer(files),
  goBack: () => client.goBack(),
  close: () => client.close(),
}

process.on('SIGTERM', async () => { await open.end?.(); process.exit(0) })
for await (const line of createInterface({ input: process.stdin })) {
  const told = JSON.parse(line)
  if (told.reply !== undefined) {
    const call = waiting.get(told.reply)
    waiting.delete(told.reply)
    if (told.lost || told.unsent) call?.reject(Object.assign(new Error('lost'), { unsent: told.unsent === true }))
    else call?.resolve(told.value)
    continue
  }
  // Not awaited: what it does may need replies that come on later lines.
  const act = Object.hasOwn(acts, told.do ?? 'start') ? acts[told.do ?? 'start'] : async () => { throw new Error(`There is no ${told.do}`) }
  Promise.resolve().then(() => act(told)).then(value => say({ id: told.id, value: value ?? null }), error => say({ id: told.id, error: error.message }))
}
await open.end?.() // or a browser stays, and covers what comes after
process.exit(0) // whoever started it is gone
