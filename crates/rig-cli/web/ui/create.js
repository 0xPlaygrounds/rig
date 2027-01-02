// The new agent starts on the selected agent's machine, not where the window is.
import { asked } from './asked.js'
import { form } from './list.js'

export function create(page) {
  let active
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
    const plain = 'This session runs an older Rig, where a new agent gets no name or directory.'
    if (page.older.has(target)) error.textContent = `${plain} Enter starts one.`
    submit.onclick = async () => {
      if (active !== opened || target !== page.target || submit.disabled) return
      if (page.older.has(target)) {
        if (name.value.trim() || folder.value.trim()) { error.textContent = `${plain} Leave both empty.`; return }
        close()
        return page.fresh()
      }
      submit.disabled = true
      const still = asked()
      try {
        const reply = await page.call(target, { op: 'create_agent', name: name.value, folder: folder.value })
        page.comes(still, reply.made, panel, stays => {
          if (active !== opened) return
          submit.disabled = false
          if (!stays) close()
        })
      } catch (why) {
        error.textContent = why.text
        submit.disabled = why.why === 'uncertain'
      }
    }
    form(panel, name, () => submit.click(), close)
  }
  function mark() {
    if (active && active.target !== page.target) active.close()
  }
  return { commands: [{ key: 't', name: 'new agent in this session', group: 'Sessions', does: open }], mark }
}
