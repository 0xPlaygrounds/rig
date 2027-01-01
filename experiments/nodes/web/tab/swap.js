// node tab/swap.js
// Where a real click and a real key go that are sent just after one version of
// the interface took the place of another that goes once it has no more to say,
// or stays under it for a second. At once, as it was, either was lost for 50 to
// 100 ms, which run 53103491918 showed.
// Every time is of the clock of the machine, which both sides read.
import { appendFile, readFile, writeFile } from 'node:fs/promises'
import { openClient } from '../client.js'
import { screen } from '../drivers/screen.js'
import { openTab } from '../drivers/tab.js'
import { fakeNodes } from '../seam/nodes.js'
import { sleep, within } from '../seam/play.js'

const DELAYS = [0, 50, 100, 250, 1000]
const TIMES = 6
const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`../ui/${name}`, import.meta.url), 'utf8')])))
const colors = ['#16181d', '#1d1816']
const look = i => ({ ...files, 'style.css': `${files['style.css']}\nbody { background: ${colors[i % 2]}; }\n` })

const median = list => [...list].sort((a, b) => a - b)[Math.ceil(list.length / 2) - 1]
const trials = []
const typings = []

const WAYS = { 'then gone': 0, 'kept for 1 s': 1000 }
const KINDS = ['click', 'moved click', 'key']
for (const [way, late] of Object.entries(WAYS)) {
  const open = openTab()
  const targets = Array.from({ length: 4 }, (_, i) => ({ node: 'burrow', session: 's', agent: `a${i}` }))
  const nodes = fakeNodes(targets)
  let ids = 0
  let looks = 0
  const client = await openClient({
    grants: targets.map(target => ({ target, node: 'burrow', name: target.agent, write: true })),
    call: nodes.call, status: nodes.status, newId: () => `id${++ids}`, open, files: look(looks++), rehearse: async () => ({ why: null }), late,
  })
  await client.shell.show('k1')
  await client.step()
  const corner = async () => (await open.tab()).corner
  /** Where the middle of the button of an agent is on the screen. */
  const button = async i => {
    const [x, y] = await client.page().view.evaluate(i => { const { x, y, width, height } = document.querySelectorAll('#agents button')[i].getBoundingClientRect(); return [x + width / 2, y + height / 2] }, i)
    const [left, top] = await corner()
    return [x + left, y + top]
  }
  const clear = async () => {
    await client.page().view.click('textarea')
    await client.page().view.keyboard.press('Control+A')
    await client.page().view.keyboard.press('Delete')
    await client.step()
  }

  for (const kind of KINDS) for (const delay of DELAYS) for (let n = 0; n < TIMES; n++) {
    const trial = { way, kind, delay }
    trials.push(trial)
    try {
      await clear()
      await client.page().view.keyboard.type('abc')
      await client.step()
      const wanted = (n % 3) + 1
      const place = await button(wanted)
      // What there was before, by the page and by Rig: or a fault of the test passes for one of the swap.
      Object.assign(trial, { typed: await client.page().box(), kept: client.shell.draft('k1') })
      if (trial.typed !== 'abc') throw new Error(`before the change the box held ${trial.typed}`)
      // The mouse rests on what will be pressed, as that of a person who is about to.
      if (kind !== 'key') await screen('move', ...place)
      const old = client.page()
      open.strays.length = 0
      const fronted = open.nextFront()
      const offered = client.offer(look(looks++))
      const front = await within(20_000, fronted, 'It never came to the front')
      await sleep(Math.max(0, front + delay - Date.now()))
      const sent = Date.now()
      // No hand is so still that the mouse does not move with the click.
      if (kind === 'moved click') await screen('move', place[0] + 1, place[1])
      if (kind === 'key') await screen('keys', ['z'])
      else await screen('click')
      const why = await within(20_000, offered, 'It was never done')
      if (why !== null) throw new Error(why)
      await sleep(300)
      const page = client.page()
      const event = kind === 'key' ? 'keydown' : 'mousedown'
      const at = inputs => inputs.find(input => input.kind === event && input.at >= sent - 5)?.at
      const places = { new: at(page.inputs), old: at(old.inputs), tab: at(open.strays) }
      const went = Object.keys(places).filter(name => places[name] !== undefined)
      Object.assign(trial, { front, sent: sent - front, went: went.join('+') || 'nobody', took: went.length ? places[went[0]] - sent : null })
      // What counts for the person: the agent they pressed, or the text they typed.
      await client.step()
      trial.box = await page.box()
      trial.right = kind !== 'key' ? client.shell.shown() === `k${wanted + 1}` : trial.box === 'abcz'
      if (kind !== 'key') { await client.shell.show('k1'); await client.step() }
    } catch (error) { Object.assign(trial, { went: 'failed', right: false, why: error.message.split('\n')[0] }) }
  }

  // Somebody types on and on while versions come.
  for (let n = 0; n < 5; n++) {
    const typing = { way }
    typings.push(typing)
    try {
      await clear()
      const text = Array.from({ length: 60 }, (_, i) => 'abcdefghij'[i % 10]).join('')
      const offered = sleep(600).then(() => client.offer(look(looks++)))
      // With a pause in the middle that is long enough to be taken for one.
      for (const [i, letter] of [...text].entries()) { await screen('keys', [letter]); await sleep(i === 35 ? 430 + 40 * n : 60) }
      const why = await within(30_000, offered, 'It was never done')
      if (why !== null) throw new Error(why)
      await sleep(500)
      await client.step()
      typing.box = await client.page().box()
      typing.right = typing.box === text
      typing.missing = text.length - typing.box.length
    } catch (error) { Object.assign(typing, { right: false, why: error.message.split('\n')[0] }) }
  }
  await client.close()
  await open.end()
}

await writeFile('results-swap.json', JSON.stringify({ trials, typings }, null, 1))
const rows = []
for (const way of Object.keys(WAYS)) for (const kind of KINDS) for (const delay of DELAYS) {
  const these = trials.filter(trial => trial.way === way && trial.kind === kind && trial.delay === delay)
  const count = {}
  for (const { went } of these) count[went] = (count[went] ?? 0) + 1
  const took = these.map(({ took }) => took).filter(took => took !== null && took !== undefined)
  rows.push(`| ${way} | ${kind} | ${delay} | ${Object.entries(count).map(([went, n]) => `${went} ${n}`).join(', ')} | ${these.filter(({ right }) => right).length} of ${these.length} | ${took.length ? `${median(took)} (${Math.min(...took)}–${Math.max(...took)})` : ''} |`)
}
const text = ['## A click or a key just after a new version is in front, in Firefox', '', '| Way | What | ms after | Reached | Did what it was for | Arrived after, ms |', '| --- | --- | --- | --- | --- | --- |', ...rows, '',
  ...typings.map(({ way, right, missing, box, why }) => `- typing on, ${way}: ${right ? 'all 60 letters are there' : why ?? `${missing} letters missing: ${box}`}`), '',
  ...trials.filter(({ why }) => why).map(({ way, kind, delay, why }) => `- ${way}, ${kind} at ${delay}: ${why}`), ''].join('\n')
console.log(text)
if (process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY, text)
// The way the client uses. Text must never be lost, nor a click.
process.exit([...trials, ...typings].some(({ way, right }) => way === 'then gone' && !right) ? 1 : 0)
