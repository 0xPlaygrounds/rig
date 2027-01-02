// Keep native selection, including autoscroll and wrapping. A repeated click
// extends it to a logical unit, not the line the browser happened to fit.

function word(text, at) {
  for (const { index, 0: token } of text.matchAll(/\S+/g)) {
    if (index > at || index + token.length <= at) continue
    const url = /(?:https?|file):\/\/[^<>"'`]+/.exec(token)?.[0]
    const path = token.includes('/') && token.replace(/^[([{"'`]+/, '')
    if (url || path) {
      const value = (url || path).replace(/[)\]}"'`.,;:!?]+$/, '')
      const start = index + token.indexOf(value)
      if (start <= at && at < start + value.length) return [start, start + value.length]
    }
    for (const match of token.matchAll(/[\p{L}\p{M}\p{N}_-]+|[^\p{L}\p{M}\p{N}_-]+/gu)) {
      const start = index + match.index
      if (start <= at && at < start + match[0].length) return [start, start + match[0].length]
    }
  }
}

/** Syntax colouring may split one word across many text nodes. */
function unit(row, clicks, x, y) {
  const range = document.createRange()
  range.selectNodeContents(row)
  if (clicks >= 4) return range
  const hit = document.caretPositionFromPoint?.(x, y)
  const point = hit?.offsetNode ?? document.caretRangeFromPoint?.(x, y)?.startContainer
  if (!point || !row.contains(point)) return
  const line = point.parentElement.closest('p, li, pre, h1, h2, h3, h4, h5, h6, td, th, div')
  range.selectNodeContents(line)
  range.setEnd(point, hit?.offset ?? document.caretRangeFromPoint(x, y).startOffset)
  const text = line.textContent
  const at = Math.min(range.toString().length, text.length - 1)
  const bounds = clicks === 2 ? word(text, at) : [text.lastIndexOf('\n', at - 1) + 1, text.indexOf('\n', at)]
  if (!bounds) return
  const [start, end] = bounds
  const walk = document.createTreeWalker(line, NodeFilter.SHOW_TEXT)
  let from = 0
  for (let node; (node = walk.nextNode());) {
    const to = from + node.length
    if (from <= start && start < to) range.setStart(node, start - from)
    if (to >= end && end >= 0) { range.setEnd(node, end - from); return range }
    from = to
  }
  range.setEnd(line, line.childNodes.length)
  return range
}

export function selection(page) {
  const log = page.$('log')
  const copied = Object.assign(document.createElement('span'), { id: 'copied', role: 'status' })
  page.$('status').prepend(copied)
  document.addEventListener('selectionchange', () => { if (getSelection().isCollapsed) copied.textContent = '' })
  let pressed
  log.addEventListener('mousedown', event => {
    const row = event.target.closest('.chat > [data-id]')
    pressed = event.isTrusted && row && !event.shiftKey && !event.button && !event.target.closest('button') ? event : null
  })
  document.addEventListener('mouseup', event => {
    const down = pressed
    pressed = null
    if (!down || event.button || !event.isTrusted) return
    const selected = getSelection()
    if (down.detail > 1 && Math.hypot(down.clientX - event.clientX, down.clientY - event.clientY) < 4) {
      const range = unit(down.target.closest('.chat > [data-id]'), down.detail, down.clientX, down.clientY)
      if (range) { selected.removeAllRanges(); selected.addRange(range) }
    }
    if (selected.isCollapsed || !log.contains(selected.anchorNode) || !log.contains(selected.focusNode)) return
    const text = selected.toString()
    if (!text) return
    // The editable frame has no clipboard permission. Copy only the visible selection on release.
    const plain = e => { e.preventDefault(); e.clipboardData.setData('text/plain', text) }
    document.addEventListener('copy', plain, { once: true })
    const ok = document.execCommand('copy')
    document.removeEventListener('copy', plain)
    if (!ok) return page.notice('Copy failed. Press Ctrl+C to copy the selection.')
    const count = text.replace(/\n$/, '').split('\n').length
    copied.textContent = `Copied ${count} line${count === 1 ? '' : 's'}`
  })
}
