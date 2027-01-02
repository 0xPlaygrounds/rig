// Session and agent names have distinct owners. Effort belongs to the current model.
export function profile(page) {
  let active
  async function open(kind) {
    const target = page.target
    if (!target) return page.notice('Choose an agent first.')
    if (page.tooOld()) return
    active?.close()
    const panel = page.row('agent-profile', '')
    const remove = page.over(panel)
    const close = () => { remove(); active = null }
    const form = active = { target, close }
    const name = kind === 'rename'
    const label = page.row('title', name ? 'Rename agent' : kind === 'effort' ? 'Reasoning effort' : 'Model')
    const input = Object.assign(document.createElement('input'), { ariaLabel: label.textContent })
    const choices = document.createElement('datalist')
    choices.id = 'agent-options'
    const error = page.row('error', '')
    const save = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Save' })
    const back = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Cancel', onclick: close })
    panel.append(label, input, choices, save, back, error)
    // The row of names shows an agent's own only beside others of its session.
    let session = name && page.agents.filter(({ group, number }) => number && group === page.agent?.group).length === 1
    if (name) {
      const which = Object.assign(document.createElement('button'), { type: 'button' })
      const says = () => {
        label.textContent = input.ariaLabel = session ? 'Rename session' : 'Rename agent'
        which.textContent = session ? 'Rename agent instead' : 'Rename session instead'
      }
      says()
      panel.append(which)
      which.onclick = () => {
        session = !session
        says()
        input.value = ''
        input.focus()
      }
    } else {
      input.setAttribute('list', choices.id)
      page.call(target, { op: 'model_options' }).then(options => {
        if (active !== form) return
        input.placeholder = options[kind] ?? ''
        for (const item of options[`${kind}s`]) choices.append(new Option(item.label ?? item, item.name ?? item))
      }, reason => { error.textContent = reason.text })
    }
    input.focus()
    save.onclick = async () => {
      if (target !== page.target || active !== form || save.disabled) return
      const value = input.value.trim()
      save.disabled = true
      try {
        const reply = await page.call(target, name ? { op: 'rename', name: value, session } : { op: 'model', [kind]: value })
        if (active !== form) return
        close()
        for (const note of reply.notices ?? []) page.notice(note)
      } catch (reason) {
        error.textContent = reason.text
        save.disabled = reason.why === 'uncertain'
      }
    }
    panel.onkeydown = event => {
      if (event.isComposing) return
      if (event.key === 'Escape') close()
      if (event.key === 'Enter' && event.target === input) { event.preventDefault(); save.click() }
    }
  }
  return {
    commands: [
      { key: 'r', name: 'rename agent or session', group: 'Sessions', does: () => open('rename') },
      { key: 'm', name: 'choose the model', group: 'Sessions', does: () => open('model') },
      { name: 'reasoning effort', group: 'Sessions', does: () => open('effort') },
    ],
    mark() { if (active && active.target !== page.target) active.close() },
  }
}
