// The helpers that an agent has: a row of their own while it is in sight, each with a small fox that
// is a kit of its agent's. In the row of names there are only the agents that the person made, each
// with the mark of all that are below it.
import { seedOf, stream } from './cloth.js'
import { INK, breed, genesOf, head } from './ink.js'

const SIGN = { Working: '●', Starting: '○', Waiting: '?', Failed: '✗', Uncertain: '✗', Unknown: '–' }
/** What matters most of a whole tree comes first. */
const FIRST = ['Waiting', 'Working', 'Starting']

/** `agents` by whom each belongs to. One whose agent is not there is as one that the person made. */
export function family(agents) {
  const by = new Map(agents.map(agent => [agent.target, agent]))
  const above = agent => (agent?.of && agent.of !== agent.target ? by.get(agent.of) : undefined)
  const top = agent => { for (let i = 0; i < agents.length && above(agent); i++) agent = above(agent); return agent }
  /** It and all below it, each before its own helpers. */
  const tree = (agent, seen = new Set()) => seen.has(agent) ? [] : (seen.add(agent), [agent, ...agents.filter(one => above(one) === agent).flatMap(one => tree(one, seen))])
  /** The state to show for all of them. */
  const state = all => FIRST.find(state => all.some(agent => agent.state === state)) ?? all[0].state
  return { above, top, tree, state }
}

const kits = new Map()
/** The genes of a helper, always the same: those of a kit of its agent's fox. */
function genes(agent, parent) {
  if (!kits.has(agent.target)) kits.set(agent.target, breed([{ g: parent, name: '', from: [] }], 1, .35, stream(seedOf(agent.target)))[0]?.g ?? parent)
  return kits.get(agent.target)
}

export const kin = page => {
  const bar = Object.assign(document.createElement('div'), { id: 'kin', hidden: true })
  bar.setAttribute('role', 'group')
  bar.setAttribute('aria-label', 'Helpers of this agent')
  page.$('agents').before(bar)
  const buttons = new Map()

  function draw() {
    const { above, top, tree, state } = family(page.agents)
    const root = top(page.agent)
    for (const [i, agent] of page.agents.entries()) {
      const button = page.$('agents').children[i]
      if (!button) continue
      button.hidden = !!above(agent)
      const all = tree(agent)
      if (button.hidden || all.length < 2) continue
      const now = state(all)
      button.dataset.state = now
      if (SIGN[now]) button.lastChild.textContent = SIGN[now]
      if (agent === root) button.setAttribute('aria-current', 'true')
    }
    const all = root ? tree(root) : []
    bar.hidden = all.length < 2
    for (const [key, button] of buttons) if (bar.hidden || !all.some(agent => agent.target === key)) { button.remove(); buttons.delete(key) }
    if (bar.hidden) return
    const parent = root.fox?.genes ? genesOf(root.fox.genes) : INK
    for (const [i, agent] of all.entries()) {
      if (!buttons.has(agent.target)) {
        const button = Object.assign(document.createElement('button'), { type: 'button' })
        button.append(Object.assign(document.createElement('canvas'), { ariaHidden: true }), page.row('name', ''), page.row('mark', ''))
        buttons.set(agent.target, button)
      }
      const button = buttons.get(agent.target)
      if (bar.children[i] !== button) bar.insertBefore(button, bar.children[i] ?? null)
      const [canvas, name, mark] = button.children
      const here = agent.target === page.target
      const awake = FIRST.includes(agent.state)
      const words = [agent.name, SIGN[agent.state] ?? (agent.unseen ? '*' : '')]
      for (const [j, node] of [name, mark].entries()) if (node.textContent !== words[j]) node.textContent = words[j]
      button.setAttribute('aria-current', here)
      button.dataset.state = agent.state
      button.title = button.ariaLabel = `${agent.name}, ${agent.status}`
      button.onclick = () => page.show(page.agents.find(one => one.target === agent.target))
      const looks = `${here} ${awake}`
      if (button.dataset.looks === looks) continue
      button.dataset.looks = looks
      head(canvas, agent === root ? parent : genes(agent, parent), here ? '#000000' : awake ? '#ffffff' : '#a3a7b1', here ? '#ffffff' : '#101114', awake)
    }
  }
  function step(by) {
    const { top, tree } = family(page.agents)
    const all = page.agent ? tree(top(page.agent)) : []
    if (all.length < 2) return page.notice('This agent has no helpers.')
    page.show(all[(all.indexOf(page.agent) + by + all.length) % all.length])
  }
  page.kin = step
  return {
    hear: { world: draw, turn: draw },
    mark: draw,
    commands: [
      { key: 'Tab', name: 'next helper', group: 'Helpers', does: () => step(1) },
      { name: 'helper before', group: 'Helpers', does: () => step(-1) },
    ],
  }
}
