// What a session of an older Rig cannot do. Where a newer one opens a form, it opens one too, as the
// person may type on without a look, and those words are for no model.
import { form } from './list.js'

export const older = page => {
  let close
  /** Whether the agent in sight is in such a session. Then that is said, and what is typed next goes nowhere. */
  page.tooOld = () => {
    const { target } = page
    if (!page.older.has(target)) return false
    close?.()
    const panel = page.row('too-old', '')
    const field = Object.assign(document.createElement('input'), { ariaLabel: 'Not sent', placeholder: 'What you type here is not sent' })
    const done = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Close' })
    panel.append(page.row('', 'This session runs an older Rig, which cannot do that here. One that you start now can.'), field, done)
    const remove = page.over(panel)
    close = () => { page.keep(field.value, target); close = null; remove() }
    done.onclick = () => close()
    form(panel, field, () => {}, () => close())
    return true
  }
  let last
  return { mark() { if (last !== page.target) close?.(); last = page.target } }
}
