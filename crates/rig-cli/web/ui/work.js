// Sample only the agent in sight. One request at a time, irrespective of how fast a tool prints.
export function work(page) {
  let reading = false
  const paint = ({ calls, finished, omitted }) => {
    const chat = page.$('log').querySelector('.chat:not([hidden])')
    if (!chat) return
    const tool = id => chat.querySelector(`.tool[data-id="${CSS.escape(id)}"]`)
    const say = (node, name, text) => {
      const old = node.querySelector(`.${name}`)
      if (!text) old?.remove()
      else if (!old) node.append(page.row(name, text))
      else if (old.textContent !== text) old.textContent = text
    }
    for (const old of chat.querySelectorAll('.progress,.printing')) {
      if (!calls.some(c => c.id === old.parentNode.dataset.id)) old.remove()
    }
    for (const { id, holds, elapsed, progress, output } of calls) {
      const node = tool(id)
      if (!node?.matches('.waiting,.running')) continue
      const clock = elapsed == null ? '' : `${elapsed}s`
      const held = holds.length ? `held: ${holds.join(', ')}` : ''
      say(node, 'progress', [held, clock, progress].filter(Boolean).join(' · '))
      say(node, 'printing', output)
    }
    say(chat, 'omitted', omitted ? `${omitted} more calls running` : '')
    for (const { id, exit, lines } of finished) {
      const node = tool(id)
      if (!node) continue
      const ended = exit?.exited != null ? `exit ${exit.exited}` : exit?.replaceAll('_', ' ')
      const range = lines && (lines.count ? `lines ${lines.first}–${lines.first + lines.count - 1} of ${lines.total}` : `no lines of ${lines.total}`)
      say(node, 'ended', [ended, range].filter(Boolean).join(' · '))
    }
  }
  async function sample() {
    const target = page.target
    if (!target || !page.call || reading || document.hidden || page.agent?.state === 'Unknown') return
    reading = true
    try {
      const snapshot = await page.call(target, { op: 'work' })
      if (target === page.target) paint(snapshot)
    } catch {
      // A previous build may not know this operation. Its ordinary transcript stays usable.
    } finally { reading = false }
  }
  setInterval(sample, 1000)
  return {}
}
