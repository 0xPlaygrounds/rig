// node run.js plain | servo | chrome | chromium | firefox | webkit
// Plays every trace to the shipped client, to good edits and to broken ones,
// and fails if any verdict is not the one traces/edits.js gives.
import { spawn } from 'node:child_process'
import { appendFile, readFile, writeFile } from 'node:fs/promises'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { play, sleep, within } from './seam/play.js'
import { rehearse } from './seam/rehearse.js'
import { openClient } from './client.js'
import { engineOf } from './drivers/engine.js'
import { fakeNodes } from './seam/nodes.js'
import { before, shortcuts, traces } from './traces/traces.js'
import { broken, escapes, good } from './traces/edits.js'
import { control } from './control.js'
import { TARGETS } from './bench/workload.js'

const engine = process.argv[2] ?? 'plain'
const seed = Number(process.env.SEED ?? 1)
const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))
const open = await engineOf(engine)

const verdict = (files, set) => rehearse(open, files, set, seed)

const results = []
function record(edit, wanted, { why, ms }, old) {
  const right = (why === null) === (wanted === 'passes')
  results.push({ edit, wanted, right, why, ms, before: old && (old.why ?? 'passes') })
  console.log(`${right ? 'ok   ' : 'WRONG'} ${edit}: ${why ?? 'passes'} (${ms} ms)${old ? ` | PR 3951's: ${old.why ?? 'passes'}` : ''}`)
}

for (const [name, right, why] of await control(open, files)) {
  results.push({ edit: `two nodes: ${name}`, wanted: name.endsWith(', spoiled') ? 'fails' : 'passes', right, why })
  console.log(`${right ? 'ok   ' : 'WRONG'} two nodes: ${name}: ${why ?? 'passes'}`)
}

record('the shortcuts', 'passes', await verdict(files, shortcuts))
record('as shipped', 'passes', await verdict(files, traces), await verdict(files, { before }))

// The same client as another program drives it: a line each way, and the nodes are on its side.
{
  const start = performance.now()
  const target = { node: 'burrow', session: 's', agent: 'main' }
  const nodes = fakeNodes([target])
  const child = spawn(process.execPath, [fileURLToPath(new URL('serve.js', import.meta.url)), engine], { stdio: ['pipe', 'pipe', 'inherit'] })
  const say = value => child.stdin.write(`${JSON.stringify(value)}\n`)
  const waiting = new Map()
  let ids = 0
  createInterface({ input: child.stdout }).on('line', line => {
    const said = JSON.parse(line)
    if (said.call) (said.status ? nodes.status(said.status) : nodes.call(said.target, said.op)).then(value => say({ reply: said.call, value }), () => say({ reply: said.call, lost: true }))
    else waiting.get(said.id)?.(said)
  })
  const ask = async what => {
    const id = ++ids
    const { value, error } = await within(60_000, new Promise(resolve => { waiting.set(id, resolve); say({ id, ...what }) }), `No answer to ${what.do ?? 'the start'}`)
    if (error) throw new Error(error)
    return value
  }
  let why = null
  try {
    await ask({ grants: [{ target, node: 'burrow', name: 'main', write: true }], status: true })
    await ask({ do: 'show', key: 'k1' })
    await ask({ do: 'write', text: 'hello' })
    await ask({ do: 'enter' })
    for (const end = performance.now() + 3000; !nodes.ledger.length && performance.now() < end;) await ask({ do: 'step' })
    nodes.add(target, 'answer', 'found')
    await ask({ do: 'step' })
    const { readable, digest } = await ask({ do: 'screen' })
    const [tried] = await ask({ do: 'evidence' })
    // A version can be offered and taken back over the same line.
    const offers = []
    if (engine !== 'plain') offers.push(typeof await ask({ do: 'offer', files: broken['sends twice'](files) }) === 'string', (await ask({ do: 'screen' })).digest === digest)
    offers.push(await ask({ do: 'offer', files: good['a new panel'](files) }) === null, (await ask({ do: 'screen' })).digest !== digest)
    await ask({ do: 'goBack' })
    offers.push((await ask({ do: 'screen' })).digest === digest)
    if (offers.includes(false)) why = `offers: ${offers}`
    else if (nodes.ledger.length !== 1 || !readable.includes('found') || tried.digest !== digest || !tried.shown) why = JSON.stringify({ ledger: nodes.ledger, readable, digest, tried })
  } catch (error) { why = error.message }
  await ask({ do: 'close' }).catch(() => {})
  const gone = new Promise(resolve => { child.once('exit', resolve) })
  child.kill()
  await within(10_000, gone, 'It did not end').catch(() => child.kill('SIGKILL'))
  record('driven by another program', 'passes', { why, ms: Math.round(performance.now() - start) })
}

if (engine !== 'plain') {
  // This one is in use all the while. Nothing done to a candidate may reach it.
  const live = await open(files)
  await live.tell(traces.switch[0].tell)
  let told = 1
  const works = async () => {
    const word = `still${told}x${seed}`
    await live.tell([{ t: 'items', at: told++, items: [{ k: 'text', text: word }] }])
    await play([{ once: word }], live, seed)
  }
  for (const [set, wanted] of [[good, 'passes'], [broken, 'fails'], [escapes, 'passes']]) {
    for (const [name, edit] of Object.entries(set)) {
      const edited = edit(files)
      record(name, wanted, await verdict(edited, traces), await verdict(edited, { before }))
      await works()
    }
  }
  if (open.tab) {
    // In a tab an edit is tried beside the page in use. The person must not notice.
    const start = performance.now()
    const typed = 'a'.repeat(30)
    const typing = (async () => { await live.write('b'); for (const letter of typed) { await live.key(letter); await sleep(30) } })()
    const [{ why }] = await Promise.all([verdict(good['other colors'](files), traces), typing])
    const box = await live.box()
    record('types on while an edit is tried', 'passes', { why: why ?? (box === `b${typed}` ? null : `the box holds ${box}`), ms: Math.round(performance.now() - start) })
    await live.key('Control+A')
    await live.key('Delete')
  }
  await play([{ write: 'kept' }, { enter: true }, { sent: [{ t: 'prompt', target: 'k1', text: 'kept' }] }], live, seed)
  await live.close()

  // The same through a whole client, as a person meets it: only what passed is ever in use.
  {
    const start = performance.now()
    const target = { node: 'burrow', session: 's', agent: 'main' }
    const nodes = fakeNodes([target])
    let ids = 0
    let why = null
    let client
    const expect = (right, problem) => { if (!right) throw new Error(problem) }
    try {
      client = await openClient({ grants: [{ target, node: 'burrow', name: 'main', write: true }], call: nodes.call, newId: () => `id${++ids}`, open, files, rehearse: files => verdict(files, traces) })
      await client.shell.show('k1')
      nodes.add(target, 'approval', JSON.stringify({ pending: 'p', title: 'write a file', body: '' }))
      await client.step()
      const first = await client.screen()
      expect(first.readable.some(text => text.includes('asked for approval: write a file')) && first.readable.some(text => text.includes('waits for you')), 'an open approval is not shown')
      nodes.add(target, 'approved', 'p'); nodes.add(target, 'answer', 'found')
      await client.step()
      expect(!(await client.screen()).laid.some(text => text.includes('waits for you')), 'a settled approval still waits')

      await client.page().write('half')
      expect(await client.offer(broken['sends twice'](files)) !== null, 'a broken version went live')
      expect((await client.screen()).digest === first.digest && !client.evidence.at(-1).shown, 'a broken version is in use')
      expect(await client.offer(good['a new panel'](files)) === null, `a good version was refused: ${client.evidence.at(-1).why}`)
      const second = await client.screen()
      expect(second.digest !== first.digest && second.readable.includes('found') && second.readable.some(text => text.includes('letters')), 'the new version does not show what was there')
      expect(await client.page().box() === 'half', 'the unsent text is gone')
      // Who was typing types on, without a click into the page that came in between.
      await client.page().key('x')
      expect(await client.page().box() === 'halfx', `the keys go elsewhere after a change: ${await client.page().box()}`)
      await client.goBack()
      expect((await client.screen()).digest === first.digest, 'it did not go back')
    } catch (error) { why = error.message } finally { await client?.close() }
    record('a whole client', 'passes', { why, ms: Math.round(performance.now() - start) })
  }

  // One that passed hangs later. Whoever holds it notices and puts the last good one back.
  const from = performance.now()
  const hung = await open(escapes['hangs on a notice'](files))
  const why = await within(10_000, hung.tell([{ t: 'notice', text: 'hi' }]), 'Nobody noticed').then(() => null, error => error.message)
  await hung.close()
  const back = await verdict(files, { replaced: traces.replaced })
  const recovered = why !== null && back.why === null
  record('goes back after a hang', 'passes', { why: recovered ? null : `${why}; ${back.why}`, ms: Math.round(performance.now() - from) })
}

const waits = results.filter(({ edit }) => Object.hasOwn(good, edit)).map(({ ms }) => ms).sort((a, b) => a - b)
const waited = waits.length ? `A good edit has its verdict after ${waits[Math.ceil(waits.length / 2) - 1]} ms (${waits[0]}–${waits.at(-1)}, ${waits.length} edits), wanted ${TARGETS['good edit to a verdict'].p50}` : ''
console.log(waited)
if (engine === 'tab' || engine === 'servo') {
  const { lost } = await import('./drivers/screen.js')
  console.log(`clicks that reached no page at first: ${lost.length}, ms after a page was put in front: ${lost.join(', ')}`)
}
const missed = results.filter(({ wanted, before }) => wanted === 'fails' && before === 'passes').map(({ edit }) => edit)
const wrong = results.filter(({ right }) => !right)
await writeFile(`results-${engine}.json`, JSON.stringify({ engine, seed, results, missed }, null, 1))
if (process.env.GITHUB_STEP_SUMMARY) {
  const cell = text => String(text ?? '').replaceAll('|', '\\|').replaceAll('<', '&lt;')
  await appendFile(process.env.GITHUB_STEP_SUMMARY, [`## ${engine}, seed ${seed}: ${results.length - wrong.length} of ${results.length} as expected`, '',
    waited, '',
    `Broken edits that PR 3951's questions let through: ${missed.length} (${missed.join(', ')})`, '',
    '| Client | Expected | Verdict | ms | PR 3951 |', '| --- | --- | --- | --- | --- |',
    ...results.map(({ edit, wanted, right, why, ms, before }) => `| ${right ? '' : '**WRONG** '}${edit} | ${wanted} | ${cell(why ?? 'passes')} | ${ms ?? ''} | ${cell(before)} |`), ''].join('\n'))
}
process.exit(wrong.length ? 1 : 0) // a browser that hangs must not keep this alive
