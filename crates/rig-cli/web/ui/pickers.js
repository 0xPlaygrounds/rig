// A command may start its picker on a later update of the session.
import { asked } from './asked.js'
import { picker } from './picker.js'

export function pickers(page) {
  let current, timer, panel, pending
  function hide() {
    panel?.remove()
    panel = null
  }
  function check(target = page.target, still = asked()) {
    if (target !== page.target) return
    clearTimeout(timer)
    current = target
    pending = null
    if (!target || !page.call) return
    read(target, 3, still)
  }
  async function read(target, attempts, still) {
    const request = pending = page.call(target, { op: 'picker' })
    try {
      const { picker: data } = await request
      if (pending !== request || page.target !== target) return
      if (data?.id !== panel?.id || data?.revision !== panel?.revision) {
        const inside = panel?.root.contains(document.activeElement)
        hide()
        if (data) show(target, data, inside || still())
      }
      if (panel || attempts > 0) timer = setTimeout(() => read(target, attempts - 1, still), panel ? 1200 : 300)
    } catch (error) {
      if (pending === request && panel) page.notice(error.text)
    }
  }
  function show(target, data, takes) {
    const root = page.row('session-picker', '')
    const { id, revision } = data
    const here = panel = { id, revision, root, remove: page.over(root) }
    async function send(op, items, text) {
      if (panel !== here || page.target !== target || root.inert) return
      const still = asked()
      root.inert = true
      clearTimeout(timer)
      pending = null
      try {
        const result = await page.call(target, { ...op === 'cancel' ? { op: 'cancel' } : { op: 'choose' }, id, revision, items, text })
        if (panel !== here) return
        hide()
        if (result.show) {
          const agent = page.agents.find(agent => agent.target === result.show)
          if (agent) page.leads(still, agent, `${agent.name} is ready.`)
          else page.notice('The selected agent is not listed in this window.')
        }
      } catch (error) {
        if (panel !== here) return
        page.notice(error.text)
        root.inert = false
      }
      check(target, still)
    }
    picker(root, data, (ids, text) => send('choose', ids, text), () => send('cancel'), takes)
  }
  return { check, mark() {
    if (current === page.target) return
    hide()
    check()
  } }
}
