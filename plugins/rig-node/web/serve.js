// node serve.js plain | chrome | firefox | webkit
// The client for the program that has the links: one JSON value per line each
// way. `Page` of rig-nodes, in that program, says what to tell it and takes
// what it asks for.
//
//   in   { id, do, ... }        start { files } | screen | step | evidence | write { text } | enter
//                               press { words } | offer { files } | goBack | close
//   out  { id, value } or { id, error }
//   in   { tell: [...] }        for the page in use
//   out  { asked: {...} }       what the page asks for, after a step
//   out  { all: n }             everything, for a new page
//   in   { all: n, tell: [...] }
// Without `files` it starts with the shipped page.
import { readFile } from 'node:fs/promises'
import { createInterface } from 'node:readline'
import { openClient } from './client.js'
import { engineOf } from './drivers/engine.js'
import { rehearse } from './seam/rehearse.js'
import { traces } from './traces/traces.js'

const open = await engineOf(process.argv[2] ?? 'plain')
const shipped = async () => Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))
const say = value => process.stdout.write(`${JSON.stringify(value)}\n`)

const waiting = new Map()
let count = 0
const shell = {
  asked: asked => say({ asked }),
  all(take) { waiting.set(++count, take); say({ all: count }) },
}

let client
const acts = {
  async start({ files }) { client = await openClient({ shell, open, files: files ?? await shipped(), rehearse: files => rehearse(open, files, traces, 1) }) },
  screen: () => client.screen(),
  step: () => client.step(),
  evidence: async () => client.evidence,
  write: ({ text }) => client.page().write(text),
  enter: () => client.page().enter(),
  press: ({ words }) => client.page().press(words),
  offer: ({ files }) => client.offer(files),
  goBack: () => client.goBack(),
  close: () => client.close(),
}

for await (const line of createInterface({ input: process.stdin })) {
  const told = JSON.parse(line)
  if (told.all) {
    waiting.get(told.all)?.(told.tell)
    waiting.delete(told.all)
  } else if (told.tell) client?.tell(told.tell)
  else {
    // Not awaited: what it does may need lines that come later.
    const act = Object.hasOwn(acts, told.do) ? acts[told.do] : async () => { throw new Error(`There is no ${told.do}`) }
    Promise.resolve().then(() => act(told)).then(value => say({ id: told.id, value: value ?? null }), error => say({ id: told.id, error: error.message }))
  }
}
process.exit(0) // whoever started it is gone
