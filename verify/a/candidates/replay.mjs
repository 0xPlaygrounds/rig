// Run the shipped reconnect logic with one pending prompt and a closed event stream.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'
import { randomUUID } from 'node:crypto'

const source = await readFile('plugins/rig-node/web/tab/tab.js', 'utf8')
const listen = source.match(/^async function listen\(\) \{[\s\S]*?^\}/m)?.[0]
assert.ok(listen)
for (const said of [true, false]) {
  const action = { t: 'prompt', text: 'hello', target: 'a' }
  const unsettled = [{ id: 'first', action, said }]
  const calls = []
  await runInNewContext(`let line; ${listen}; listen()`, {
    token: 'open', target: null, unsettled, AbortController, TextDecoderStream,
    note() {}, keep() {}, crypto: { randomUUID },
    say: (...messages) => calls.push(...messages),
    fetch: async () => new Response(''),
  })
  assert.equal(calls.length, 1)
  const { act } = calls[0]
  assert.equal(act.id, 'first')
  assert.equal(Boolean(act.action.again), said)
  assert.equal(act.action.target, action.target)
  assert.equal(act.action.text, action.text)
}
