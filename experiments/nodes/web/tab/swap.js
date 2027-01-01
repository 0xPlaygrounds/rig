// node tab/swap.js
// Two ways for one version of the interface to take the place of another while a
// person works, with real keys and clicks in the Firefox that is installed.
// Every time is of the clock of the machine, which both sides read.
import { appendFile, readFile, writeFile } from 'node:fs/promises'
import { samePlace, topRow, wheel } from '../bench/daily.js'
import { random } from '../bench/workload.js'
import { openClient } from '../client.js'
import { lost, screen } from '../drivers/screen.js'
import { openTab } from '../drivers/tab.js'
import { fakeNodes } from '../seam/nodes.js'
import { sleep, within } from '../seam/play.js'

const WAYS = ['at rest', 'handed over']
const KINDS = ['click', 'moved click', 'key']
/** Those below 100 ms are counted on their own: at once, as it was, all was lost from 0 to 50. */
const DELAYS = [0, 20, 50, 80, 100, 250, 1000]
const TIMES = 5
const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`../ui/${name}`, import.meta.url), 'utf8')])))
let looks = 0
/** Another version each time. */
const look = () => ({ ...files, 'style.css': `${files['style.css']}\nbody { background: ${['#16181d', '#1d1816'][looks++ % 2]}; }\n` })

const [trials, typings, others] = [[], [], []]
for (const way of WAYS) {
  const open = openTab()
  const targets = Array.from({ length: 4 }, (_, i) => ({ node: 'burrow', session: 's', agent: `a${i}` }))
  const nodes = fakeNodes(targets)
  for (let i = 0; i < 60; i++) nodes.add(targets[0], 'answer', `answer ${i}\n\nand more\n\nof it`)
  let ids = 0
  const client = await openClient({
    grants: targets.map(target => ({ target, node: 'burrow', name: target.agent, write: true })),
    call: nodes.call, status: nodes.status, newId: () => `id${++ids}`, open, files: look(), rehearse: async () => ({ why: null }), way,
  })
  await client.shell.show('k1')
  await client.step()
  const view = () => client.page().view
  /** Where the middle of a button is on the screen. */
  const button = async i => {
    const [x, y] = await view().evaluate(i => { const { x, y, width, height } = document.querySelectorAll('#agents button')[i].getBoundingClientRect(); return [x + width / 2, y + height / 2] }, i)
    const [left, top] = (await open.tab()).corner
    return [x + left, y + top]
  }
  const begin = async text => {
    await view().click('textarea')
    await view().keyboard.press('Control+A')
    await view().keyboard.press('Delete')
    if (text) await view().keyboard.type(text)
    await client.step()
    const box = await client.page().box()
    if (box !== text) throw new Error(`before the change the box held ${JSON.stringify(box)}`)
  }
  const offered = async promise => { const why = await within(60_000, promise, 'It was never done'); if (why !== null) throw new Error(why) }

  for (const kind of KINDS) for (const delay of DELAYS) for (let n = 0; n < TIMES; n++) {
    const trial = { way, kind, delay }
    trials.push(trial)
    try {
      await begin('abc')
      const wanted = (n % 3) + 1
      const place = await button(wanted)
      // The mouse rests on what will be pressed, as that of a person who is about to.
      if (kind !== 'key') await screen('move', ...place)
      const old = client.page()
      open.strays.length = 0
      const fronted = open.nextFront()
      const done = offered(client.offer(look()))
      done.catch(() => {})
      const front = await within(20_000, fronted, 'It never came to the front')
      await sleep(Math.max(0, front + delay - Date.now()))
      const sent = Date.now()
      // No hand is so still that the mouse does not move with the click.
      if (kind === 'moved click') await screen('move', place[0] + 1, place[1])
      if (kind === 'key') await screen('keys', ['z'])
      else await screen('click')
      await done
      await sleep(300)
      const page = client.page()
      const event = kind === 'key' ? 'keydown' : 'mousedown'
      const at = inputs => inputs.find(input => input.kind === event && input.at >= sent - 5)?.at
      const places = { new: at(page.inputs), old: at(old.inputs), tab: at(open.strays) }
      const went = Object.keys(places).filter(name => places[name] !== undefined)
      Object.assign(trial, { sent: sent - front, went: went.join('+') || 'nobody', took: went.length ? places[went[0]] - sent : null })
      await client.step()
      trial.box = await page.box()
      trial.shown = client.shell.shown()
      // What counts for the person: the agent they pressed, or the text they typed.
      trial.right = kind === 'key' ? trial.box === 'abcz' : trial.shown === `k${wanted + 1}`
      // A lost letter is one thing, a text that is not theirs another.
      const text = kind === 'key' || trial.shown === 'k1' ? trial.box : client.shell.draft('k1')
      trial.old = text !== 'abc' && text !== 'abcz'
      if (trial.shown !== 'k1') { await client.shell.show('k1'); await client.step() }
    } catch (error) { Object.assign(trial, { went: 'failed', right: false, why: error.message.split('\n')[0] }) }
  }

  // Somebody writes as people do, with pauses between words and while they think, and versions come.
  for (let n = 0; n < 6; n++) {
    const typing = { way, kind: 'with pauses' }
    typings.push(typing)
    const r = random(100 + n)
    try {
      await begin('')
      const text = Array.from({ length: 12 }, () => ['the', 'quick', 'fox', 'naps', 'by', 'warm', 'fire'][r.below(7)]).join(' ')
      const spaces = [...text].flatMap((letter, i) => letter === ' ' ? [i] : [])
      // The long ones are about as long as each way waits, so that letters fall around the change.
      const long = new Map([[spaces[2], 350 + r.below(300)], [spaces[5], 1900 + r.below(600)], [spaces[8], 700 + r.below(700)], [spaces[10], 2000 + r.below(500)]])
      const done = sleep(300).then(() => offered(client.offer(look())))
      done.catch(() => {})
      for (const [i, letter] of [...text].entries()) {
        await screen('keys', [letter === ' ' ? 'space' : letter])
        await sleep(long.get(i) ?? 70 + r.below(letter === ' ' ? 180 : 90))
      }
      await done
      await sleep(500)
      await client.step()
      Object.assign(typing, { text, box: await client.page().box() })
      typing.right = typing.box === text
    } catch (error) { Object.assign(typing, { right: false, why: error.message.split('\n')[0] }) }
  }

  const other = async (name, work) => {
    const from = { way, name }
    others.push(from)
    try { from.why = await work() ?? null } catch (error) { from.why = error.message.split('\n')[0] }
  }
  await other('the cursor stays where it was', async () => {
    await begin('hello')
    for (let i = 0; i < 2; i++) await view().keyboard.press('ArrowLeft')
    await offered(client.offer(look()))
    await sleep(300)
    await view().keyboard.type('x')
    const box = await client.page().box()
    if (box !== 'helxlo') return `the box holds ${box}`
  })
  await other('the place where one reads stays', async () => {
    await begin('')
    await wheel(view(), -900)
    await client.step()
    const before = await topRow(view())
    await offered(client.offer(look()))
    await sleep(500)
    const after = await topRow(view())
    if (!samePlace(before, after)) return `from ${JSON.stringify(before)} to ${JSON.stringify(after)}`
  })
  if (way === 'at rest') await other('who never rests is asked, and keeps the text when they press the button', async () => {
    await begin('')
    let changed = false
    const old = client.page()
    const done = offered(client.offer(look())).then(() => { changed = true })
    done.catch(() => {})
    let text = ''
    for (let i = 0; i < 90; i++) { const letter = 'abcdefghij'[i % 10]; await screen('keys', [letter]); text += letter; await sleep(80) }
    if (changed || client.page() !== old) return 'it changed while the person was typing'
    // Where tab.css puts it, at the right edge.
    const [left, top] = (await open.tab()).corner
    await screen('move', left + 940, top + 290)
    await screen('click')
    await within(3000, done, 'the button did nothing')
    await sleep(300)
    await view().keyboard.type('x')
    const box = await client.page().box()
    if (box !== `${text}x`) return `the box holds ${box}`
  })
  await client.close()
  await open.end()
}

await writeFile('results-swap.json', JSON.stringify({ trials, typings, others, lost }, null, 1))
const of = (list, which) => { const these = list.filter(which); return `${these.filter(({ right }) => right).length} of ${these.length}` }
const rows = KINDS.flatMap(kind => DELAYS.map(delay => `| ${kind} | ${delay} | ${WAYS.map(way => {
  const these = trials.filter(trial => trial.way === way && trial.kind === kind && trial.delay === delay)
  const count = {}
  for (const { went } of these) count[went] = (count[went] ?? 0) + 1
  return `${these.filter(({ right }) => right).length} of ${these.length} (${Object.entries(count).map(([went, n]) => `${went} ${n}`).join(', ')})`
}).join(' | ')} |`))
const text = ['## A change of version under the hands of a person, in Firefox', '',
  `| | | ${WAYS.join(' | ')} |`, '| --- | --- | --- | --- |', ...rows, '',
  `| In all | ${WAYS.join(' | ')} |`, '| --- | --- | --- |',
  `| In the first 100 ms | ${WAYS.map(way => of(trials, trial => trial.way === way && trial.delay < 100)).join(' | ')} |`,
  `| From 100 ms on | ${WAYS.map(way => of(trials, trial => trial.way === way && trial.delay >= 100)).join(' | ')} |`,
  `| A text that is not theirs came | ${WAYS.map(way => trials.filter(trial => trial.way === way && trial.old).length).join(' | ')} |`,
  `| Writing with pauses | ${WAYS.map(way => of(typings, typing => typing.way === way)).join(' | ')} |`, '',
  ...typings.filter(({ right }) => !right).map(({ way, text, box, why }) => `- writing, ${way}: ${why ?? `wrote "${text}", found "${box}"`}`),
  ...others.map(({ way, name, why }) => `- ${way}, ${name}: ${why ?? 'yes'}`),
  ...trials.filter(({ why }) => why).map(({ way, kind, delay, why }) => `- ${way}, ${kind} at ${delay}: ${why}`),
  `- clicks of the test itself that had to be made again, ms after a change: ${lost.join(', ') || 'none'}`, ''].join('\n')
console.log(text)
if (process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY, text)
/** What may not happen to either: a loss after 100 ms, a text that is not theirs, or one that is not whole. */
const failed = way => trials.some(trial => trial.way === way && (trial.old || trial.why || trial.delay >= 100 && !trial.right)) || [...typings, ...others].some(one => one.way === way && (one.right === false || one.why))
process.exit(failed('at rest') ? 1 : 0)
