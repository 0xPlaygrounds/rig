// Overlay one row without moving the transcript or repeating the prompt in a selection.
export function sticky(page) {
  const log = page.$('log')
  const pin = Object.assign(page.row('', ''), { id: 'pinned', hidden: true, ariaHidden: 'true' })
  log.after(pin)
  const prompts = new WeakMap()
  let chat, rows, shown
  function update() {
    const current = log.querySelector('.chat:not([hidden])')
    if (current !== chat) {
      if (chat) size.unobserve(chat)
      chat = current
      rows = chat?.getElementsByClassName('prompt')
      if (chat) size.observe(chat)
    }
    const edge = log.getBoundingClientRect().top
    const height = parseFloat(getComputedStyle(log).lineHeight)
    let from = 0, to = rows?.length ?? 0
    while (from < to) {
      const mid = (from + to) >> 1
      if (rows[mid].getBoundingClientRect().bottom <= edge) from = mid + 1
      else to = mid
    }
    const overlaps = rows?.[from]?.getBoundingClientRect().top < edge + height
    const prompt = !overlaps && log.clientHeight >= 2 * height && rows?.[from - 1]
    pin.hidden = !prompt
    if (!prompt) return
    pin.style.top = `${log.offsetTop}px`
    if (prompt !== shown) {
      shown = prompt
      pin.dataset.prompt = prompts.get(prompt).replace(/\s+/g, ' ').trim()
    }
  }
  const size = new ResizeObserver(update)
  size.observe(log)
  log.addEventListener('scroll', update)
  return {
    row({ kind, text }, node) {
      if (kind !== 'user') return
      node.classList.add('prompt')
      prompts.set(node, text)
    },
    mark() { requestAnimationFrame(update) },
    hear: { whole() { requestAnimationFrame(update) } },
  }
}
