// The session chooses the commands. Arguments and replies never enter a draft.
import { pickers } from './pickers.js'

export function sessionCommands(page) {
  const menus = pickers(page)
  page.checkPicker = menus.check
  const commands = []
  let current, close, request
  function mark() {
    if (!page.call) return
    menus.mark()
    const target = page.target
    if (current === target) return
    current = target
    close?.()
    commands.length = 0
    page.commandsChanged()
    if (!target) return
    const loading = request = page.call(target, { op: 'commands' })
    loading.then(result => {
      if (request !== loading || target !== page.target) return
      for (const entry of result.commands) {
        commands.push({ group: 'Session', name: entry.name, does: () => open(target, entry) })
      }
      page.commandsChanged()
      page.older.delete(target)
      // Nobody asked for the list but the page itself. An older session has none.
    }, error => { if (error.why === 'refused') page.older.add(target) })
  }

  function open(target, { name, args, help }) {
    if (page.target !== target) return
    close?.()
    // In the window it asks, and then ends this session, as Ctrl+B E does.
    if (name === '/quit') return page.send({ t: 'end' })
    const panel = page.row('session-command', '')
    const line = Object.assign(document.createElement('input'), { value: `${name} `, ariaLabel: 'Command' })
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
    panel.onkeydown = event => {
      if (event.isComposing) return
      if (event.key === 'Escape') { event.preventDefault(); dismiss() }
      if (event.key === 'Enter' && event.target === line) { event.preventDefault(); send() }
    }
    run.onclick = send
    if (args) line.focus()
    else send()
  }
  return { commands, mark, key(event) {
    if (event.key !== 'Escape' || !close) return false
    close()
    return true
  } }
}
