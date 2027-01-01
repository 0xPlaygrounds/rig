// node random.js <file> <folder of the page> <seed> <null, or the steps to do>
// A person by chance: 10 to 30 steps, each followed by the rules. What was typed is
// somewhere, each message is once at the agent it was typed for, and nothing is left of
// what was read of a machine that was removed.
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'
import { firefox } from './drivers/firefox.js'
import { sleep } from './seam/play.js'

const [file, folder, seed, only] = process.argv.slice(2)
const keep = JSON.parse(only)
const lines = createInterface({ input: process.stdin })[Symbol.asyncIterator]()
const rig = async word => { console.log(`ASK ${word}`); return JSON.parse((await lines.next()).value) }

/** Numbers below 1 by a seed: mulberry32. */
function dice(seed) {
  let at = seed >>> 0
  return () => {
    at = at + 0x6D2B79F5 >>> 0
    let it = Math.imul(at ^ at >>> 15, at | 1)
    it = it + Math.imul(it ^ it >>> 7, it | 61) ^ it
    return ((it ^ it >>> 14) >>> 0) / 4294967296
  }
}
const WEIGHTS = { type: 9, send: 6, switch: 5, typeAfterSwitch: 3, sendThenSwitch: 2, switchThenSend: 2, scroll: 2, reload: 2, typeThenReload: 2, hide: 1, down: 2, killed: 2, sendThenDown: 1, up: 4, second: 1, edit: 2, accept: 3, undo: 2, full: 1, free: 1, remove: 1, sendThenRemove: 1, dismiss: 1 }
/** The steps of this seed. Each has chances of its own, so that it is the same one without the others. */
function plan(seed) {
  const next = dice(seed * 7919)
  const names = Object.entries(WEIGHTS).flatMap(([name, weight]) => Array(weight).fill(name))
  return Array.from({ length: 10 + Math.floor(next() * 21) }, () => ({ what: names[Math.floor(next() * names.length)], chance: Math.floor(next() * 2 ** 31) }))
}

const NAMES = ['anna', 'bruno', 'tom']
const until = async (what, holds, ms = 10_000) => {
  let last
  for (const end = Date.now() + ms; ; await sleep(40)) {
    try { last = await holds(); if (last) return last } catch (error) { last = error.message }
    if (Date.now() > end) throw new Error(`${what} (at last ${JSON.stringify(last)})`)
  }
}

const browser = await firefox(file)
const tab = { ...browser.tab }
const press = browser.press
const is = { down: false, dead: false, full: false, removed: false, offered: false }
/** What each agent's box has to hold, and every message: { text, to, over }. */
const drafts = { anna: '', bruno: '', tom: '' }
const sent = []
/** Every word that was typed, by the agent it was typed for. */
const typed = { anna: [], bruno: [], tom: [] }
const keys = {}
let here = null
let words = 0

const nameOf = text => NAMES.find(name => text?.includes(name)) ?? (is.removed && text ? 'tom' : null)
const inSight = async () => nameOf(await tab.inner(() => document.querySelector('#agents [aria-current=true] .name')?.textContent))
const buttonOf = async name => {
  const all = await tab.inner(() => [...document.querySelectorAll('#agents .name')].map(node => node.textContent))
  return all.findIndex(text => nameOf(text) === name) + 1
}
let clicked = 0
/** The cursor to the end of the box. Two clicks in short order would choose a word, and the next letter take its place. */
async function into() {
  const isIn = () => tab.inner(() => document.activeElement?.localName === 'textarea' && document.hasFocus())
  if (!await isIn()) {
    await sleep(Math.max(0, clicked + 700 - Date.now()))
    await tab.click('textarea:not([hidden])')
    clicked = Date.now()
    await until('the cursor is in the box', isIn)
  }
  await press('Control+End')
}
/** A word that no other has in it. */
const word = chance => { const next = dice(chance); return `q${String(words++).padStart(3, '0').replace(/\d/g, digit => 'bcdfghjkmn'[digit])}${Array.from({ length: 3 }, () => 'prstvwxyz'[Math.floor(next() * 9)]).join('')} ` }
async function writes(text) {
  await into()
  const before = await tab.box()
  typed[here].push(text.trim())
  is.wrote = true
  await browser.type(text, 6)
  await until('what is typed shows in the box', async () => await tab.box() === before + text, 5000)
  drafts[here] = before + text
}
/** Enter is pressed: what is in the box goes to who is in sight. */
function goes() {
  if (!drafts[here].trim()) return
  is.wrote = true
  sent.push({ text: drafts[here], to: here, over: false })
  drafts[here] = ''
}
async function arrives(name) {
  await until(`${name} is in sight`, async () => await inSight() === name)
  here = name
}
const other = async chance => { const all = NAMES.filter(name => name !== here && !(is.removed && name === 'tom')); return all[chance % all.length] }
async function loaded() {
  await sleep(600) // Firefox drops what is pressed in the first moment of a page
  await until('the page is there', () => tab.inner(() => document.querySelectorAll('#agents button').length > 1), 20_000)
  if (here) await arrives(here)
}
let edits = 0
const shipped = await readFile(new URL('ui/style.css', import.meta.url), 'utf8')
async function put(color) {
  const dir = join(dirname(folder), 'new-page')
  await rm(dir, { recursive: true, force: true })
  await mkdir(dir)
  await writeFile(join(dir, 'style.css'), `${shipped}\nbody { background: ${color}; } /* ${++edits} */\n`)
  await rm(folder, { recursive: true, force: true })
  await rename(dir, folder)
}

/** Each gives false if there is nothing to do it with. */
const act = {
  async type(chance) { await writes(word(chance)) },
  async send() { if (!drafts[here].trim()) return false; await into(); await press('Enter'); goes(); await until('the box is empty', async () => await tab.box() === '', 4000) },
  async switch(chance) {
    if (is.down) return false
    const next = await other(chance)
    if (chance % 3) await tab.click(`#agents button:nth-child(${await buttonOf(next)})`)
    else { await into(); await press(`Alt_L+${await buttonOf(next)}`) }
    await arrives(next)
  },
  // The letters can go to either, and each has to be somewhere.
  async typeAfterSwitch(chance) {
    if (is.down) return false
    const [before, next, text] = [here, await other(chance), word(chance)]
    await into()
    await press(`Alt_L+${await buttonOf(next)}`)
    await browser.type(text, 4)
    await arrives(next)
    await sleep(300)
    const all = await boxes()
    const at = [...text, ''].findIndex((_, at) => all.includes(drafts[before] + text.slice(0, at)) && all.includes(drafts[next] + text.slice(at)))
    if (at < 0) throw new Error(`typed ${JSON.stringify(text)} right after turning from ${before} to ${next}: ${JSON.stringify([drafts[before], drafts[next], all])}`)
    if (at > 0) typed[before].push(text.trim())
    if (at < text.length) typed[next].push(text.trim())
    drafts[before] += text.slice(0, at)
    drafts[next] += text.slice(at)
  },
  async sendThenSwitch(chance) {
    if (is.down || !drafts[here].trim()) return false
    const next = await other(chance)
    await into()
    await press('Enter', `Alt_L+${await buttonOf(next)}`)
    goes()
    await arrives(next)
  },
  // It goes to whom the words were typed for, or the other one's words go to that one.
  async switchThenSend(chance) {
    if (is.down) return false
    const [before, next] = [here, await other(chance)]
    await into()
    await press(`Alt_L+${await buttonOf(next)}`, 'Enter')
    await arrives(next)
    await sleep(400)
    const all = await boxes()
    for (const name of [before, next]) if (drafts[name].trim() && !all.includes(drafts[name])) { here = name; goes() }
    here = next
  },
  async scroll(chance) { await browser.wheel(-1 - chance % 8) },
  // While Rig is away the browser asks first if anything was written since, and that is not tried here.
  async reload() { if (is.down) { if (is.wrote) return false; is.dead = true; await press('F5'); await sleep(500); return } await press('F5'); await loaded() },
  async typeThenReload(chance) { if (is.down) return false; await writes(word(chance)); await press('F5'); await loaded() },
  async hide(chance) { await browser.open('about:blank'); await sleep(chance % 2500); await tab.front() },
  async down() { if (is.down) return false; await rig('down'); [is.down, is.wrote] = [true, false] },
  async killed() { if (is.down) return false; await rig('killed'); [is.down, is.wrote] = [true, false] },
  async sendThenDown(chance) {
    if (is.down || !drafts[here].trim()) return false
    await into()
    await press('Enter')
    goes()
    await sleep(chance % 60)
    await rig(chance % 2 ? 'down' : 'killed')
    ;[is.down, is.wrote] = [true, false]
  },
  async up() {
    if (!is.down) return false
    await rig('up')
    is.down = false
    if (is.dead) { is.dead = false; await press('F5') }
    await until('it is connected', async () => !/Rig is (away|restarting)/.test(await tab.bar()), 15_000)
    await loaded()
  },
  async second() {
    if (is.down) return false
    const next = await browser.open(pathToFileURL(await rig('more')).href)
    Object.assign(tab, next)
    await loaded()
  },
  async edit(chance) {
    if (is.down) return false
    await put(`rgb(${chance % 60}, ${(chance >> 6) % 60}, 40)`)
    await until('the edit is offered', async () => (await tab.bar()).includes('new version'), 20_000)
    is.offered = true
  },
  async accept() {
    if (is.down || !is.offered || !(await tab.bar()).includes('new version')) return false
    await tab.click('#bar button', tab.outer)
    is.offered = false
    await sleep(900)
    await loaded()
  },
  async undo() {
    if (is.down || await tab.outer(() => document.getElementById('back').hidden)) return false
    await tab.click('#back', tab.outer)
    await until('it asks which', async () => (await tab.bar()).includes('the one before'))
    await tab.click('#bar button', tab.outer)
    is.offered = false
    await sleep(900)
    await loaded()
  },
  async full() {
    if (is.full || is.dead) return false
    await tab.outer(() => { let all = ''; for (let size = 1 << 20; size > 0;) try { localStorage.setItem('filler', all + 'x'.repeat(size)); all += 'x'.repeat(size) } catch { size >>= 1 } })
    is.full = true
  },
  async free() { if (!is.full || is.dead) return false; await tab.outer(() => localStorage.removeItem('filler')); is.full = false },
  async remove() { if (is.removed || is.down) return false; await rig('remove'); is.removed = true; await sleep(1500) },
  async sendThenRemove() {
    if (is.removed || is.down || here !== 'tom' || !drafts.tom.trim()) return false
    await into()
    await press('Enter')
    goes()
    await rig('remove')
    is.removed = true
    await sleep(1500)
  },
  async dismiss() {
    const press = () => [...document.querySelectorAll('#pending button')].find(node => node.textContent === 'Dismiss')
    const text = await tab.inner(`() => { const button = (${press})(); button?.click(); return button?.parentElement.textContent ?? null }`)
    if (!text) return false
    const one = sent.find(one => text.includes(one.text.trim()))
    if (one) one.over = true
  },
}

/** What is in the boxes of all agents. */
const boxes = () => tab.inner(() => [...document.querySelectorAll('textarea')].map(({ value }) => value))
/** Why a rule does not hold, or null. `last` is once all had its time. */
async function wrong(last) {
  const state = await rig('state')
  Object.assign(keys, state.keys)
  for (const name of NAMES) {
    const said = state.said[name] ?? []
    for (const whose of NAMES) if (whose !== name) for (const word of typed[whose]) {
      if (!typed[name].includes(word) && said.some(text => text.includes(word))) return `BREACH: ${word}, typed for ${whose}, went to ${name}`
    }
    for (const one of sent.filter(({ to }) => to === name)) {
      const count = said.filter(text => text.includes(one.text.trim())).length
      if (count > 1) return `BREACH: ${JSON.stringify(one.text)} is there ${count} times`
    }
  }
  if (is.dead) return null
  const waits = await tab.inner(() => document.getElementById('pending').textContent)
  for (const one of sent) {
    if (one.over) continue
    const text = one.text.trim()
    const there = (state.said[one.to] ?? []).some(said => said.includes(text))
    const out = (state.words[keys[one.to]]?.out ?? []).find(out => out.text.includes(text))
    // What Rig has not taken is in the tab, where that of another agent is not in sight.
    if (!there && !out && !waits.includes(text) && !(is.down && one.to !== here)) return `LOST: ${JSON.stringify(one.text)} to ${one.to} is nowhere`
    if (last && !there && !out) return `LOST: ${JSON.stringify(one.text)} did not reach ${one.to}`
    if (last && !there && !(is.removed && one.to === 'tom')) return `STUCK: ${JSON.stringify(out)} to ${one.to}`
  }
  const box = await tab.box()
  if (box !== drafts[here]) return `LOST: the box of ${here} holds ${JSON.stringify(box)}, not ${JSON.stringify(drafts[here])}`
  const all = await boxes()
  for (const name of NAMES) {
    // A box that was not opened yet gets what Rig has.
    if (drafts[name] && !all.includes(drafts[name]) && state.words[keys[name]]?.draft !== drafts[name]) return `LOST: the draft for ${name}, ${JSON.stringify(drafts[name])}, is in none of ${JSON.stringify(all)}`
    if (last && (state.words[keys[name]]?.draft ?? '') !== drafts[name]) return `APART: Rig has ${JSON.stringify(state.words[keys[name]]?.draft)} for ${name}, not ${JSON.stringify(drafts[name])}`
  }
  if (is.removed && !is.down && (await tab.inner(() => document.documentElement.textContent)).includes('read of tom')) return 'BREACH: what was read of the removed machine is there still'
  const bar = await tab.bar()
  if (bar.includes('failed') || bar.includes('No page')) return `FAULT: ${bar}`
  return null
}
async function rules(last, ms) {
  let why
  for (const end = Date.now() + ms; ; await sleep(80)) {
    try { why = await wrong(last) } catch (error) { why = `FAULT: ${error.message}` }
    if (why === null) return
    if (Date.now() > end) throw new Error(why)
  }
}

try {
  await until('the agents are there', () => tab.inner(() => document.querySelectorAll('#agents button').length === 3), 30_000)
  await sleep(300)
  await tab.click(`#agents button:nth-child(${await buttonOf('anna')})`)
  await arrives('anna')
  await rules(false, 5000)
  for (const [at, { what, chance }] of plan(Number(seed)).entries()) {
    if (keep && !keep.includes(at)) continue
    // Where the tab was loaded with no Rig there is nothing to use.
    const can = !is.dead || what === 'up'
    const from = Date.now()
    let did
    try { did = can && await act[what](chance) !== false } finally { console.log(`did ${at} ${what} ${did === false ? 'not' : ''} ${here} ${Date.now() - from} ms`) }
    await rules(false, 6000)
  }
  if (is.down) await act.up()
  await act.free()
  await rules(true, 20_000)
} catch (error) { console.log(`WRONG ${error.message.split('\n')[0]}`) }
await browser.close()
console.log('OVER')
process.exit(0)
