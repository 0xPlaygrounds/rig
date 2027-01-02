// Read the owner's own meter, not estimates from the length of the conversation.
export function status(page) {
  if (!page.call) return
  const meter = page.row('meter', '')
  page.$('context').before(meter)
  const details = Object.assign(document.createElement('button'), {
    id: 'details', type: 'button', title: 'Session and status', textContent: '…', hidden: true,
  })
  const panel = Object.assign(page.row('', ''), { id: 'measures', popover: 'auto' })
  document.body.append(panel)
  details.popoverTargetElement = panel
  meter.after(details)
  const fixed = { model: 'model', reasoning: 'effort', status: 'doing', context: 'context', others: 'others', copied: 'copied' }
  function draw({ parts = [], hide = [], version, directory, question } = {}) {
    const agent = page.agent
    const model = agent?.about?.model
    const visible = name => !hide.includes(name)
    const context = parts.some(item => item.name === 'context')
    for (const [name, id] of Object.entries(fixed)) {
      const item = page.$(id)
      if (item) item.hidden = !visible(name) || name === 'context' && context
    }
    const shown = parts.filter(({ name }) => !Object.hasOwn(fixed, name) || name === 'context' || name === 'model' && !model)
    if (question != null) shown.unshift({ name: 'question', text: `? ${question}` })
    if (version && !model && visible('model') && !shown.some(p => p.name === 'model')) shown.unshift({name: 'model', text: 'No model. Choose one with /model.'})
    shown.sort((a, b) => (b.keep ?? 255) - (a.keep ?? 255))
    meter.replaceChildren(...shown.map(({ name, text }) => {
      const item = page.row('', text)
      item.dataset.part = name
      return item
    }))
    details.hidden = !version
    if (!version && panel.matches(':popover-open')) panel.hidePopover()
    const lines = [visible('session') && agent?.session, directory, version && `Rig ${version}`,
      visible('model') && model, question != null && `Question ${question}`,
      ...parts.map(part => part.text)]
    panel.textContent = [...new Set(lines.filter(Boolean))].join('\n')
  }
  let target, timer, reading, again
  function mark() {
    if (target !== page.target) {
      target = page.target
      draw()
      clearTimeout(timer)
      timer = null
    }
    if (!target || document.hidden || page.agent?.old || timer) return
    if (reading) { again = true; return }
    timer = setTimeout(load, 100)
  }
  async function load() {
    timer = null
    if (!target || document.hidden) return
    const asked = target
    reading = true
    try {
      const snapshot = await page.call(asked, { op: 'status' })
      if (target === asked) draw(snapshot)
    } catch { if (target === asked) draw() }
    reading = false
    if (again) { again = false; mark() }
    else if (page.agent?.busy) timer = setTimeout(load, 1500)
  }
  document.addEventListener('visibilitychange', mark)
  return { mark, hear: { rows: mark } }
}
