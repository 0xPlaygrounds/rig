// Pick a destination in the window, not in a terminal on another machine.
export function navigation(page) {
  let open
  function mark() {
    if (open && open.target !== page.target) open.close()
    const bar = page.$('agents')
    const button = bar.querySelector('[aria-current=true]')
    button?.scrollIntoView({ block: 'nearest' })
  }
  new ResizeObserver(mark).observe(page.$('agents'))
  function choose(all, sending = false) {
    open?.close()
    const panel = page.row('agent-switch', '')
    const remove = page.over(panel)
    const close = () => { remove(); open = null }
    const here = open = { target: page.target, close }
    const input = Object.assign(document.createElement('input'), { placeholder: sending ? 'Send to agent' : all ? 'Every agent' : 'Choose an agent' })
    const list = page.row('items', '')
    panel.append(input, list)
    let index = 0
    function show(agent) {
      if (open !== here) return
      const destination = page.agents.find(it => it.target === agent.target)
      if (!destination || destination.old) return page.notice('That agent is not available.')
      if (sending) return compose(destination)
      close()
      page.show(destination)
    }
    function compose({ target, node, name }) {
      const message = Object.assign(document.createElement('textarea'), { ariaLabel: 'Message', rows: 3 })
      const send = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Send' })
      const cancel = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Cancel', onclick: close })
      panel.replaceChildren(`Send to ${node} / ${name}`, message, send, cancel)
      message.focus()
      send.onclick = () => {
        if (open !== here || !message.value.trim()) return
        if (!page.agents.some(agent => agent.target === target && !agent.old)) return page.notice('That agent is not available.')
        page.send({ t: 'prompt', target, text: message.value })
        close()
      }
      panel.onkeydown = event => {
        if (event.isComposing) return
        if (event.key === 'Escape') close()
        else if (event.key === 'Enter' && event.target === message && !event.shiftKey) { event.preventDefault(); send.click() }
      }
    }
    function draw() {
      const query = input.value.toLowerCase().trim()
      const words = query.split(/\s+/)
      const items = []
      for (const agent of page.agents) {
        if (!all && agent.of && !agent.busy && agent.state !== 'Waiting' && agent.target !== page.target) continue
        const text = `${agent.number || '·'}  ${agent.node} / ${agent.name}  ${agent.status}`
        if (!words.every(word => text.toLowerCase().includes(word))) continue
        items.push(Object.assign(document.createElement('button'), { type: 'button', textContent: text, onclick: () => show(agent) }))
      }
      const literal = item => item.textContent.toLowerCase().includes(query)
      if (query) items.sort((a, b) => Number(literal(b)) - Number(literal(a)))
      index = Math.max(0, Math.min(index, items.length - 1))
      list.replaceChildren(...items)
      const active = items[index]
      if (!active) { list.textContent = 'No matching agent.'; return }
      active.setAttribute('aria-selected', 'true')
      active.scrollIntoView({ block: 'nearest' })
    }
    input.oninput = () => { index = 0; draw() }
    panel.onkeydown = event => {
      if (event.isComposing) return
      const move = { ArrowUp: -1, ArrowDown: 1, PageUp: -8, PageDown: 8 }[event.key]
      if (move) { index += move; draw() }
      else if (event.key === 'Escape') close()
      else if (event.key === 'Enter' && event.target === input) list.children[index]?.click()
      else return
      event.preventDefault()
    }
    draw()
    input.focus()
  }
  async function reload() {
    const target = page.target
    if (!target) return page.notice('Choose an agent first.')
    if (page.tooOld()) return
    page.notice('This session reloads once nothing works in it.')
    try {
      const { notices } = await page.call(target, { op: 'run', line: '/reload' })
      if (target === page.target) for (const notice of notices) page.notice(notice)
    } catch (reason) { if (target === page.target) page.notice(reason.text) }
  }
  return { mark, commands: [
    { key: 's', name: 'send to an agent', group: 'Sessions', does: () => choose(true, true) },
    { key: 'T', name: 'choose an agent', group: 'Sessions', does: () => choose(false) },
    { key: 'A', name: 'every agent', group: 'Sessions', does: () => choose(true) },
    { key: 'R', name: 'reload this session', group: 'Sessions', does: reload },
  ] }
}
