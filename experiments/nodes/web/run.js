// node run.js plain | chrome | chromium | firefox | webkit
// Plays every trace to the shipped client, to good edits and to broken ones,
// and fails if any verdict is not the one traces/edits.js gives.
import { appendFile, readFile, writeFile } from 'node:fs/promises'
import { play, within } from './seam/play.js'
import { before, traces } from './traces/traces.js'
import { broken, escapes, good } from './traces/edits.js'
import { control } from './control.js'

const engine = process.argv[2] ?? 'plain'
const seed = Number(process.env.SEED ?? 1)
const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js']
  .map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))
const open = engine === 'plain' ? (await import('./drivers/plain.js')).open : (await import('./drivers/browser.js')).openIn(engine)

/** What is wrong with a client, or null. Each trace meets a fresh one. */
async function verdict(files, set) {
  const from = performance.now()
  let why = null
  for (const [name, steps] of Object.entries(set)) {
    let page
    try {
      page = await open(files)
      await play(steps, page, seed)
    } catch (error) { why = `${name}, ${error.message.split('\n')[0]}` } finally { await page?.close() }
    if (why) break
  }
  return { why, ms: Math.round(performance.now() - from) }
}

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

record('as shipped', 'passes', await verdict(files, traces), await verdict(files, { before }))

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
  await play([{ write: 'kept' }, { enter: true }, { sent: [{ t: 'prompt', target: 'k1', text: 'kept' }] }], live, seed)
  await live.close()

  // One that passed hangs later. Whoever holds it notices and puts the last good one back.
  const from = performance.now()
  const hung = await open(escapes['hangs on a notice'](files))
  const why = await within(10_000, hung.tell([{ t: 'notice', text: 'hi' }]), 'Nobody noticed').then(() => null, error => error.message)
  await hung.close()
  const back = await verdict(files, { replaced: traces.replaced })
  const recovered = why !== null && back.why === null
  record('goes back after a hang', 'passes', { why: recovered ? null : `${why}; ${back.why}`, ms: Math.round(performance.now() - from) })
}

const missed = results.filter(({ wanted, before }) => wanted === 'fails' && before === 'passes').map(({ edit }) => edit)
const wrong = results.filter(({ right }) => !right)
await writeFile(`results-${engine}.json`, JSON.stringify({ engine, seed, results, missed }, null, 1))
if (process.env.GITHUB_STEP_SUMMARY) {
  const cell = text => String(text ?? '').replaceAll('|', '\\|').replaceAll('<', '&lt;')
  await appendFile(process.env.GITHUB_STEP_SUMMARY, [`## ${engine}, seed ${seed}: ${results.length - wrong.length} of ${results.length} as expected`, '',
    `Broken edits that PR 3951's questions let through: ${missed.length} (${missed.join(', ')})`, '',
    '| Client | Expected | Verdict | ms | PR 3951 |', '| --- | --- | --- | --- | --- |',
    ...results.map(({ edit, wanted, right, why, ms, before }) => `| ${right ? '' : '**WRONG** '}${edit} | ${wanted} | ${cell(why ?? 'passes')} | ${ms ?? ''} | ${cell(before)} |`), ''].join('\n'))
}
process.exit(wrong.length ? 1 : 0) // a browser that hangs must not keep this alive
