// The session chooses the commands. Arguments and replies never enter a draft.
import { pickers } from './pickers.js'

import { form } from './list.js'
import { patient } from './line.js'

export function sessionCommands(page) {
  const menus = pickers(page)
  page.checkPicker = menus.check
  const commands = []
  let current, close, request, known
  /** Nothing once the commands of the agent in sight are known, and until then what settles as they are. An older session has none. */
  page.commandsCome = () => known ? null : request ?? load(page.target)
  function mark() {
    if (!page.call) return
    menus.mark()
    const target = page.target
    if (current === target) return
    current = target
    close?.()
    commands.length = 0
    request = null
    known = false
    page.commandsChanged()
    // Nobody asked for the list but the page itself.
    if (target) load(target).catch(() => {})
  }
  function load(target) {
    const loading = request = patient(page, { op: 'commands' }, target).then(result => {
      if (request !== loading || target !== page.target) return
      for (const entry of result.commands) {
        commands.push({ group: 'Session', name: entry.name, help: entry.help, args: entry.args, does: line => open(target, entry, line) })
      }
      known = true
      page.commandsChanged()
      page.older.delete(target)
    }, error => {
      if (error.why === 'refused') {
        if (request === loading) known = true
        page.older.add(target)
        return page.commandsChanged()
      }
      if (request === loading) request = null
      throw error
    })
    return loading
  }

  /** Runs `line` at once. Without one, a command that takes words asks for them. */
  function open(target, { name, args, help }, given) {
    if (page.target !== target) return
    close?.()
    // In the window it asks, and then ends this session, as Ctrl+B E does.
    if (name === '/quit') return page.end()
    const panel = page.row('session-command', '')
    const line = Object.assign(document.createElement('input'), { value: given ?? `${name} `, ariaLabel: 'Command' })
    const run = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Run' })
    const output = page.row('reply', help)
    const done = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Close' })
    panel.append(line, run, done, output)
    const remove = page.over(panel)
    const dismiss = close = () => { remove(); close = null }
    done.onclick = dismiss
    async function send() {
      if (target !== page.target || run.disabled || close !== dismiss) return
      run.disabled = line.disabled = true
      output.textContent = 'Running…'
      try {
        const { notices } = await page.call(target, { op: 'run', line: line.value.trim() })
        if (close !== dismiss) return
        menus.check(target)
        if (!notices.length) return dismiss()
        output.textContent = notices.join('\n')
        run.hidden = true
        done.focus()
      } catch (error) {
        if (close !== dismiss) return
        output.textContent = error.text
        if (error.why !== 'uncertain') { run.disabled = line.disabled = false; line.focus() }
      }
    }
    run.onclick = send
    form(panel, args && !given ? line : null, send, dismiss)
    if (!args || given) send()
  }
  return { commands, mark, key(event) {
    if (event.key !== 'Escape' || !close) return false
    close()
    return true
  } }
}
