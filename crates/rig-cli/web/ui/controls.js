// The menu and session controls live beside the message box. Choosing a command
// opens its field before the browser delivers the next key.
import { asked, stands } from './asked.js'
import { family } from './kin.js'
import { element, form } from './list.js'

export function controls(page, commands, hear, prefix) {
  const { $, show } = page
  const launch = $('launch'), folder = $('folder'), machine = $('machine'), model = $('start-model')
  const menu = $('commands'), list = $('list'), bar = $('confirmation')
  const current = () => page.agent?.group && page.agent
  const listed = () => page.agents.filter(agent => agent.number)
  let before, back, offer
  function send(action) {
    if (action.t === 'show') { before = page.target; withdraw(action.target) }
    rig.send(action)
  }
  function note(text, ...buttons) {
    const close = () => { bar.hidden = true; page.rest() }
    bar.replaceChildren(text, ...buttons.map(([textContent, run]) => element('button', {
      textContent, onclick() { close(); run?.() },
    })))
    offer = null
    form(bar, null, null, close)
    // Only a question is one that Esc answers. What is merely said goes by itself.
    if (buttons.length) return
    bar.oncancel = bar.onkeydown = null
    setTimeout(() => { if (bar.textContent === text) bar.hidden = true }, 6000)
  }
  const asks = () => !bar.hidden && !!bar.oncancel
  /** What comes by itself does not take away a question that waits for its answer. An offer goes for a newer one. */
  const tell = (text, ...buttons) => asks() && !(offer && buttons.length) ? page.notice(text) : note(text, ...buttons)
  function withdraw(sight) {
    if (!offer || stands(page, offer, sight)) return
    offer = null
    bar.hidden = true
    page.rest()
  }
  const ask = (action, fields, target = null) => page.call(target, { op: 'session', action, ...fields })
    .catch(error => error.why === 'uncertain' ? { unknown: true } : { failed: error.text })

  /** Something led to `agent`. Who still waits for that gets to see it, and anyone else an offer. `always` says the text to both. */
  function leads(still, agent, text, always) {
    const goes = agent && still()
    if (goes) show(agent)
    if (!agent || goes) return always && tell(text)
    const free = !asks() || offer
    tell(text, [always ? `Show ${agent.name}` : 'Show it', () => show(agent)])
    if (free) offer = agent.target
  }
  /** What was asked for and is not in the list yet, or not gone from it. */
  const coming = new Map(), ending = new Map()
  /** The agent `target` was made. `done` is for the form that asked for it, and hears whether the person is busy in it again. */
  function comes(still, target, node, done) {
    coming.set(target, { still, node, done })
    arrivals()
  }
  function arrivals() {
    withdraw()
    for (const [target, { still, node, done }] of coming) {
      const agent = page.agents.find(agent => agent.group && agent.target === target)
      if (!agent) continue
      coming.delete(target)
      done?.(!still() && node.contains(menu.hidden ? document.activeElement : returnTo))
      leads(still, agent, `${agent.name} is ready.`)
    }
    for (const [group, { name, still }] of ending) {
      if (page.agents.some(agent => agent.group === group)) continue
      ending.delete(group)
      leads(still, !current() && page.agents.find(agent => agent.group), `${name} has ended.`, true)
    }
  }
  async function act(action, agent = current(), sure = false, revision) {
    if (!agent) return
    const { target, group, session: name } = agent
    const still = asked()
    const answer = await ask(action, { sure, revision }, target)
    const again = () => act(action, agent, true, answer.asks?.revision)
    if (answer.asks) {
      const { agents, work, unsent } = answer.asks
      const busy = work ? `, and ${work === 1 ? 'one still works' : `${work} still work`}` : ''
      const other = page.agents.find(one => one.target === answer.asks.show && one.target !== page.target)
      const warning = unsent ? ` Unsent: ${unsent}. Words go into project history. Files and choices are discarded.` : ''
      note(`End the session ${name}? ${agents === 1 ? 'Its one agent' : `All ${agents} agents of it`} will stop${busy}. What was said stays saved.${warning}`, [unsent ? 'End it anyway' : 'End the session', again], ...other ? [['Show it', () => show(other)]] : [], ['Keep it'])
    } else if (action === 'end') {
      if (answer.failed) return tell(`${name} was not ended. ${answer.failed}`)
      tell(answer.unknown ? `It is not known whether ${name} ends. If it does, it goes from the list.` : `${name} is ending.`)
      ending.set(group, { name, still })
    } else if (action === 'close') {
      if (answer.failed) return tell(`${agent.name} was not closed. ${answer.failed}`, ['All right'])
      const all = listed(), at = all.findIndex(one => one.target === target)
      const near = [...all.slice(at + 1), ...all.slice(0, at).reverse()]
      const next = !answer.unknown && page.target === target && (near.find(one => one.group === group) ?? near[0])
      leads(still, next, answer.unknown ? `It is not known whether ${agent.name} was closed. If it was, it goes from the list.` : `${agent.name} was closed. What was said stays saved.`, true)
    } else if (answer.busy) {
      note(`${agent.name} is still working. It goes on beside the new agent.`, ['Start a new agent', again], ['Leave it'])
    } else if (answer.made) comes(still, answer.made)
    else note(answer.failed ? `No new agent. ${answer.failed}` : 'It is not known whether there is a new agent. If there is, it comes into the list.')
    arrivals()
  }

  hear.versions = message => { back = message.back }
  hear.machines = ({ peers }) => {
    const selected = machine.options.length ? machine.value : 'local'
    machine.replaceChildren(new Option('This machine', 'local'), ...peers.map(([id, name]) => new Option(name, id)))
    machine.value = selected
  }
  const result = $('result')
  async function choices() {
    const node = machine.value
    model.replaceChildren(new Option('the usual one', ''))
    const { model: usual, models = [], folder: where, failed } = await ask('choices', { node })
    if (node !== machine.value) return
    if (failed) result.value = failed
    model.replaceChildren(new Option(usual ?? 'the usual one', ''), ...models.map(name => new Option(name)))
    folder.title = where ? `A whole path, one from ~, or one from ${where}` : ''
  }
  machine.onchange = () => { result.value = ''; choices() }
  // The sandbox allows scripts but not native form submission.
  const button = launch.querySelector('button')
  button.onclick = async () => {
    if (button.disabled || !launch.reportValidity()) return
    const node = machine.value, id = crypto.randomUUID(), still = asked(), mine = opening
    const open = () => mine === opening && !launch.hidden
    button.disabled = true
    result.value = 'Starting. The first time on a machine this takes some minutes.'
    let answer = await ask('start', { node, id, folder: folder.value.trim(), model: model.value || null })
    while (!answer.made && !answer.failed) {
      await new Promise(done => setTimeout(done, 500))
      answer = await ask('started', { node, id })
    }
    if (mine === opening) button.disabled = false
    if (answer.failed) {
      const text = `Not started. ${answer.failed}`
      if (!open()) return tell(text)
      result.value = text
      return page.rest(folder)
    }
    comes(still, answer.made, launch, stays => {
      if (!open()) return
      result.value = ''
      if (stays) return
      folder.value = ''
      leave()
    })
  }

  const step = by => {
    const all = listed(), at = all.indexOf(family(page.agents).top(page.agent))
    show(all[(at + by + all.length) % all.length])
  }
  const needs = () => {
    const others = page.agents.filter(agent => agent.target !== page.target)
    return others.find(agent => agent.state === 'Waiting') ?? others.find(agent => agent.unseen)
  }
  const previous = () => page.agents.find(agent => agent.target === before)
  const alone = () => listed().length < 2 && 'There is only one.'
  const absent = () => !current() && 'No session is in sight.'
  const zoom = by => rig.send({ t: 'zoom', by })
  const own = [
    ['[', 'previous', () => step(-1), alone],
    [']', 'next', () => step(1), alone],
    ['1-9', 'by its number', null, () => 'Press the number itself. Ctrl and the number does it at once.'],
    ['a', 'next that needs you', () => show(needs()), () => !needs() && 'Nobody needs you now.'],
    ['Backspace', 'last shown', () => show(previous()), () => !previous() && 'There was none before.'],
    ['n', 'new session', () => { start(); choices() }],
    ['x', 'close this agent', () => act('close'), absent],
    ['E', 'end the whole session', () => act('end'), absent],
    ['f', 'foxes', hear.foxes, null, 'Foxes'],
    ['v', 'talk to this one', () => {
      send({ t: 'companion', target: page.target })
      note(`What you say, and the fox, go to ${current().name} now.`)
    }, absent, 'Foxes'],
    ['d', 'show or hide the virtual desktop', () => rig.send({ t: 'desktop' }), null, 'This window'],
    ['+', 'larger letters', () => zoom(1), null, 'This window'],
    ['-', 'smaller letters', () => zoom(-1), null, 'This window'],
    ['0', 'letters as in the terminal', () => zoom(0), null, 'This window'],
    ['b', 'back to another page', () => rig.send({ t: 'back' }), () => !back && 'No agent has changed the page.', 'This window'],
  ].map(([key, name, does, why, group = 'Sessions']) => ({ key, name, does, why, group }))

  const command = key => own.find(one => one.key === key).does()
  let chosen, rows, field, returnTo, opening
  /** Each opening is one of its own: a start that was asked for in an earlier one leaves it alone. */
  function start() {
    opening = {}
    button.disabled = false
    result.value = ''
    field = folder
    form(launch, folder, () => button.click(), leave)
    // What is typed takes the place of the last one. End keeps it.
    folder.select()
  }
  function leave() {
    launch.hidden = true
    if (menu.hidden) field = null
    page.rest()
  }
  function shut() {
    const to = returnTo
    menu.hidden = true
    field = !launch.hidden && launch.contains(to) ? to : null
    if (to?.getClientRects().length && to !== document.body && to !== $('menu')) to.focus()
    else page.line?.focus()
  }
  addEventListener('focusin', event => {
    if (field && !(menu.hidden ? launch : menu).contains(event.target)) field.focus()
  })
  addEventListener('pointerdown', event => {
    if (!menu.hidden && !menu.contains(event.target)) shut()
    if (menu.hidden) field = launch.contains(event.target) ? folder : null
  }, true)
  const all = () => [...own, ...commands()]
  function draw() {
    const groups = Map.groupBy(all(), one => one.group ?? 'This page')
    rows = []
    list.replaceChildren()
    for (const [group, items] of groups) {
      list.append(element('b', { textContent: group }))
      for (const one of items) {
        const row = element('div', { role: 'option', ariaDisabled: !!one.why?.(), onclick: () => run(one) }, element('kbd', {}, one.key), one.name)
        list.append(row)
        rows.push({ one, row })
      }
    }
    move(0)
  }
  function move(by) {
    chosen = Math.max(0, Math.min(chosen + by, rows.length - 1))
    for (const [index, { row }] of rows.entries()) row.ariaSelected = index === chosen
    rows[chosen]?.row.scrollIntoView({ block: 'nearest' })
    $('why').textContent = rows[chosen].one.why?.() || ''
  }
  function open() {
    chosen = 0
    returnTo = document.activeElement
    field = menu
    form(menu, field, () => run(rows[chosen]?.one), shut)
    draw()
  }
  function run(one) {
    if (!one) return
    if (one.why?.()) { chosen = rows.findIndex(row => row.one === one); move(0); return }
    shut()
    field = null
    one.does()
  }
  function keys(event) {
    let { key, ctrlKey, altKey, metaKey } = event
    const number = /^[1-9]$/.test(key)
    const by = { ArrowUp: -1, ArrowDown: 1, PageUp: -8, PageDown: 8 }[key]
    if (key === '=') key = '+'
    if (ctrlKey && key === 'b' && !altKey && !metaKey) {
      if (menu.hidden) open()
      else { shut(); prefix() }
    } else if (!menu.hidden) {
      if (key === 'Escape' || key === 'Enter') return false
      if (by) move(by)
      else if (ctrlKey || altKey || metaKey) return false
      else if (number) { shut(); show(listed().find(agent => agent.number === Number(key))) }
      else run(rows.find(row => row.one.key === key)?.one)
    } else if (page.closes?.(event)) command('x')
    else if (altKey || metaKey) return false
    else if (ctrlKey && number) show(listed().find(agent => agent.number === Number(key)))
    else if (ctrlKey && ['+', '-', '0'].includes(key)) command(key)
    else return false
    return true
  }
  addEventListener('keydown', event => {
    if (event.isComposing || !keys(event)) return
    event.preventDefault()
    event.stopImmediatePropagation()
  }, true)
  $('menu').onclick = () => open()
  return { send, arrivals, comes, leads, menu: open, command, commands: all, end: () => command('E'), fresh: () => act('fresh'), commandsChanged() { if (!menu.hidden) draw() } }
}
