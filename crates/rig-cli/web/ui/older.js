// What a session of an older Rig cannot do. Where a newer one opens a form, it opens one too, as the
// person may type on without a look, and those words are for no model.
import { form } from './list.js'

export const older = page => {
  let close
  /** Whether the session of `target` says that it knows nothing of what has the bit `of`, such as 1 for its commands. What its node does not tell is asked, and one refusal says nothing about the rest. */
  page.lacks = (target, of = 1) => {
    const knows = page.agents.find(agent => agent.target === target)?.commands
    return knows !== undefined && !(knows & of)
  }
  /** Whether that is so of the agent in sight. Then that is said, and what is typed next goes nowhere. */
  page.tooOld = of => {
    const { target } = page
    if (!page.lacks(target, of)) return false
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
