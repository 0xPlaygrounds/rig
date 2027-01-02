// The new agent starts on the selected agent's machine, not where the window is.
import { form } from './list.js'

export function create(page) {
  let active, made
  function open() {
    const target = page.target
    if (!target) return page.notice('Choose an agent first.')
    active?.close()
    const panel = page.row('new-agent', '')
    const remove = page.over(panel)
    const close = () => { remove(); active = null }
    const opened = active = { target, close }
    const field = (ariaLabel, placeholder) => Object.assign(document.createElement('input'), { ariaLabel, placeholder })
    const name = field('New agent name', 'Name (optional)')
    const folder = field('Working directory', 'Directory (leave blank for the same one)')
    const submit = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Start' })
    const cancel = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Cancel', onclick: close })
    const error = page.row('error', '')
    panel.append(`New agent on ${page.agent.node}`, name, folder, submit, cancel, error)
    submit.onclick = async () => {
      if (active !== opened || target !== page.target || submit.disabled) return
      submit.disabled = true
      try {
        const reply = await page.call(target, { op: 'create_agent', name: name.value, folder: folder.value })
        if (active !== opened) return
        close()
        made = { target, key: reply.made }
        mark()
      } catch (why) {
        error.textContent = why.text
        submit.disabled = why.why === 'uncertain'
      }
    }
    form(panel, name, () => submit.click(), close)
  }
  function mark() {
    if (active && active.target !== page.target) active.close()
    if (made?.target !== page.target) made = null
    if (!made) return
    const agent = page.agents.find(agent => agent.target === made.key)
    if (agent) { made = null; page.show(agent) }
  }
  const commands = [{ key: 't', name: 'new agent in this session', group: 'Sessions', does: open }]
  // An older session takes no name or folder. There the window's own command makes a plain one.
  return { get commands() { return page.older.has(page.target) ? [] : commands }, mark }
}
