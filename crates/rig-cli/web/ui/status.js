// Read the owner's own meter, not estimates from the length of the conversation.
export function status(page) {
  if (!page.call) return
  const meter = page.row('meter', '')
  page.$('context').before(meter)
  const names = new Set(['turn', 'tokens', 'cache', 'cost', 'budget'])
  function draw(parts) {
    const shown = parts.filter(part => names.has(part.name))
    meter.replaceChildren(...shown.map(({ name, text }) => {
      const item = page.row('', text)
      item.dataset.part = name
      return item
    }))
    meter.title = shown.map(part => part.text).join(' · ')
  }
  let target, timer, reading, again
  function mark() {
    if (target !== page.target) {
      target = page.target
      draw([])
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
      const { parts } = await page.call(asked, { op: 'status' })
      if (target === asked) draw(parts)
    } catch { if (target === asked) draw([]) }
    reading = false
    if (again) { again = false; mark() }
    else if (page.agent?.busy) timer = setTimeout(load, 1500)
  }
  document.addEventListener('visibilitychange', mark)
  return { mark, hear: { rows: mark } }
}
