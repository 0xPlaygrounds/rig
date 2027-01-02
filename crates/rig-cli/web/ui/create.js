// The new agent starts on the selected agent's machine, not where the window is.
export function create(page) {
  let active, made
  function open() {
    const target = page.target
    if (!target) return page.notice('Choose an agent first.')
    active?.close()
    const panel = page.row('new-agent', '')
    const remove = page.over(panel)
    const close = () => { remove(); active = null }
    const form = active = { target, close }
    const field = (ariaLabel, placeholder) => Object.assign(document.createElement('input'), { ariaLabel, placeholder })
    const name = field('New agent name', 'Name (optional)')
    const folder = field('Working directory', 'Directory (leave blank for the same one)')
    const submit = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Start' })
    const cancel = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Cancel', onclick: close })
    const error = page.row('error', '')
    panel.append(`New agent on ${page.agent.node}`, name, folder, submit, cancel, error)
    name.focus()
    submit.onclick = async () => {
      if (active !== form || target !== page.target || submit.disabled) return
      submit.disabled = true
      try {
        const reply = await page.call(target, { op: 'create_agent', name: name.value, folder: folder.value })
        if (active !== form) return
        close()
        made = { target, key: reply.made }
        mark()
      } catch (why) {
        error.textContent = why.text
        submit.disabled = why.why === 'uncertain'
      }
    }
    panel.onkeydown = event => {
      if (event.isComposing) return
      if (event.key === 'Escape') close()
      if (event.key !== 'Enter' || ![name, folder].includes(event.target)) return
      event.preventDefault()
      if (event.target === name) folder.focus()
      else submit.click()
    }
  }
  function mark() {
    if (active && active.target !== page.target) active.close()
    if (made?.target !== page.target) made = null
    if (!made) return
    const agent = page.agents.find(agent => agent.target === made.key)
    if (agent) { made = null; page.show(agent) }
  }
  return { commands: [{ key: 't', name: 'new agent in this session', group: 'Sessions', does: open }], mark }
}
