// node run.js plain | chrome | chromium | firefox | webkit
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
import { shortcuts, traces } from './traces/traces.js'
import { broken, escapes, good } from './traces/edits.js'

const engine = process.argv[2] ?? 'plain'
const seed = Number(process.env.SEED ?? 1)
const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))
const open = await engineOf(engine)

const verdict = (files, set) => rehearse(open, files, set, seed)

const results = []
function record(edit, wanted, { why, ms }) {
  const right = (why === null) === (wanted === 'passes')
  results.push({ edit, wanted, right, why, ms })
  console.log(`${right ? 'ok   ' : 'WRONG'} ${edit}: ${why ?? 'passes'} (${ms} ms)`)
}

/** What a page is told, and what it asked for. */
const begin = rows => {
  const world = { t: 'world', nodes: [{ name: 'burrow', why: null }], agents: [{ target: 'k1', node: 'burrow', name: 'main', status: 'idle', busy: false }] }
  const asked = []
  const draft = () => { const last = asked.findLast(({ t }) => t === 'draft' || t === 'prompt'); return last?.t === 'draft' ? last.text : '' }
  return { rows, asked, all: () => [world, { t: 'chat', target: 'k1', draft: draft(), place: '', first: 0, rows: [...rows], pending: [] }] }
}

record('the shortcuts', 'passes', await verdict(files, shortcuts))
record('as shipped', 'passes', await verdict(files, traces))

// The client as another program drives it, a line each way.
{
  const start = performance.now()
  const rig = begin([])
  const child = spawn(process.execPath, [fileURLToPath(new URL('serve.js', import.meta.url)), engine], { stdio: ['pipe', 'pipe', 'inherit'] })
  const say = value => child.stdin.write(`${JSON.stringify(value)}\n`)
  const waiting = new Map()
  let ids = 0
  createInterface({ input: child.stdout }).on('line', line => {
    const said = JSON.parse(line)
    if (said.all) say({ all: said.all, tell: rig.all() })
    else if (said.asked) rig.asked.push(said.asked)
    else waiting.get(said.id)?.(said)
  })
  const ask = async what => {
    const id = ++ids
    const { value, error } = await within(60_000, new Promise(resolve => { waiting.set(id, resolve); say({ id, ...what }) }), `No answer to ${what.do}`)
    if (error) throw new Error(error)
    return value
  }
  let why = null
  try {
    await ask({ do: 'start' })
    await ask({ do: 'write', text: 'hello' })
    await ask({ do: 'enter' })
    const prompts = () => rig.asked.filter(({ t }) => t === 'prompt')
    for (const end = performance.now() + 3000; !prompts().length && performance.now() < end;) await ask({ do: 'step' })
    rig.rows.push({ kind: 'user', text: 'hello' }, { kind: 'agent', text: 'found' })
    say({ tell: [{ t: 'rows', at: 0, rows: rig.rows }] })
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
    else if (prompts().length !== 1 || prompts()[0].text !== 'hello' || !readable.includes('found') || tried.digest !== digest || !tried.shown) why = JSON.stringify({ asked: rig.asked, readable, digest, tried })
  } catch (error) { why = error.message }
  await ask({ do: 'close' }).catch(() => {})
  child.kill()
  record('driven by another program', 'passes', { why, ms: Math.round(performance.now() - start) })
}

if (engine !== 'plain') {
  // This one is in use all the while. Nothing done to a candidate may reach it.
  const live = await open(files)
  await live.tell(traces.switch[0].tell)
  let told = 1
  const works = async () => {
    const word = `still${told}x${seed}`
    await live.tell([{ t: 'rows', at: told++, rows: [{ kind: 'agent', text: word }] }])
    await play([{ once: word }], live, seed)
  }
  for (const [set, wanted] of [[good, 'passes'], [broken, 'fails'], [escapes, 'passes']]) {
    for (const [name, edit] of Object.entries(set)) {
      const edited = edit(files)
      record(name, wanted, await verdict(edited, traces))
      await works()
    }
  }
  await play([{ write: 'kept' }, { enter: true }, { sent: [{ t: 'prompt', target: 'k1', text: 'kept' }] }], live, seed)
  await live.close()

  // The same through a whole client, as a person meets it: only what passed is ever in use.
  {
    const start = performance.now()
    const rig = begin([{ kind: 'agent', text: 'found' }])
    let why = null
    let client
    const expect = (right, problem) => { if (!right) throw new Error(problem) }
    try {
      const shell = { asked: action => rig.asked.push(action), all: take => take(rig.all()) }
      client = await openClient({ shell, open, files, rehearse: files => verdict(files, traces) })
      await client.step()
      const first = await client.screen()
      expect(first.readable.some(text => text.includes('found')), 'it does not show what there is')

      await client.page().write('half')
      expect(await client.offer(broken['sends twice'](files)) !== null, 'a broken version went live')
      expect((await client.screen()).digest === first.digest && !client.evidence.at(-1).shown, 'a broken version is in use')
      expect(await client.offer(good['a new panel'](files)) === null, `a good version was refused: ${client.evidence.at(-1).why}`)
      const second = await client.screen()
      expect(second.digest !== first.digest && second.readable.some(text => text.includes('found')) && second.readable.some(text => text.includes('letters')), 'the new version does not show what was there')
      expect(await client.page().box() === 'half', 'the unsent text is gone')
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
const waited = waits.length ? `A good edit has its verdict after ${waits[Math.ceil(waits.length / 2) - 1]} ms (${waits[0]}–${waits.at(-1)}, ${waits.length} edits)` : ''
console.log(waited)
const wrong = results.filter(({ right }) => !right)
await writeFile(`results-${engine}.json`, JSON.stringify({ engine, seed, results }, null, 1))
if (process.env.GITHUB_STEP_SUMMARY) {
  const cell = text => String(text ?? '').replaceAll('|', '\\|').replaceAll('<', '&lt;')
  await appendFile(process.env.GITHUB_STEP_SUMMARY, [`## ${engine}, seed ${seed}: ${results.length - wrong.length} of ${results.length} as expected`, '',
    waited, '',
    '| Client | Expected | Verdict | ms |', '| --- | --- | --- | --- |',
    ...results.map(({ edit, wanted, right, why, ms }) => `| ${right ? '' : '**WRONG** '}${edit} | ${wanted} | ${cell(why ?? 'passes')} | ${ms ?? ''} |`), ''].join('\n'))
}
process.exit(wrong.length ? 1 : 0) // a browser that hangs must not keep this alive
