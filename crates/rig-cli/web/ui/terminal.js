// A workspace belongs to the session, and only its current attachment may take input.
import { asked } from './asked.js'

export function terminal(page) {
  let current, timer, panel, token
  function hide() {
    panel?.remove()
    panel = null
  }
  function mark() {
    if (current === page.target) return
    current = page.target
    hide()
    refresh()
  }
  function refresh(still = asked()) {
    clearTimeout(timer)
    token = null
    if (current && page.call) read(current, still)
  }
  async function read(target, still) {
    const request = token = page.call(target, { op: 'terminal' })
    try {
      const { terminal } = await request
      if (request !== token || target !== page.target) return
      if (panel?.id !== terminal?.id) {
        const inside = panel?.root.contains(document.activeElement)
        hide()
        if (terminal) show(target, terminal, inside || still())
      }
      if (panel && panel.screen.textContent !== terminal.text) panel.screen.textContent = terminal.text
    } catch (reason) {
      if (request !== token) return
      if (reason.why === 'refused' || reason.why === 'invalid') return hide()
      if (panel) page.notice(reason.text)
    }
    timer = setTimeout(() => read(target, still), panel ? 150 : 1500)
  }
  function show(target, { id, name }, takes) {
    const root = page.row('held-terminal', '')
    const screen = page.row('output', '')
    root.tabIndex = 0
    root.append(page.row('title', `${name} · Ctrl+B W to detach`), screen)
    const remove = page.over(root)
    const here = panel = { id, root, screen, remove() { observer.disconnect(); remove() } }
    here.prefix = () => send({ op: 'terminal_key', key: 'ctrl+b' })
    let queue = Promise.resolve()
    function send(fields) {
      queue = queue.then(async () => {
        if (panel !== here || page.target !== target || here.failed) return
        try {
          await page.call(target, { id, ...fields })
          if (panel === here) refresh()
        } catch (reason) {
          if (panel === here) {
            here.failed = true
            page.notice(`${reason.text} Reopen the workspace before typing again.`)
          }
        }
      })
    }
    const observer = new ResizeObserver(() => {
      const style = getComputedStyle(screen)
      const cols = Math.floor(screen.clientWidth / (parseFloat(style.fontSize) * 0.6))
      const rows = Math.floor(screen.clientHeight / parseFloat(style.lineHeight))
      if (cols && rows) send({ op: 'terminal_size', cols, rows })
    })
    observer.observe(screen)
    root.onkeydown = event => {
      if (event.isComposing || event.metaKey || event.ctrlKey && event.shiftKey && event.key === 'V') return
      const { key, ctrlKey, altKey, shiftKey } = event
      if (key.length > 1 && !/^(?:F\d+|Arrow\w+|Home|End|PageUp|PageDown|Insert|Delete|Enter|Escape|Tab|Backspace)$/.test(key)) return
      event.preventDefault()
      event.stopPropagation()
      const prefix = (ctrlKey ? 'ctrl+' : '') + (altKey ? 'alt+' : '') + (shiftKey && key.length > 1 ? 'shift+' : '')
      const value = key === ' ' ? 'space' : key === 'Escape' ? 'esc' : key.replace(/^Arrow/, '')
      send({ op: 'terminal_key', key: prefix + value })
    }
    root.onpaste = event => {
      event.preventDefault()
      send({ op: 'terminal_paste', text: event.clipboardData.getData('text/plain') })
    }
    if (takes) root.focus()
  }
  async function run(action) {
    const target = page.target
    if (!target) return page.notice('Choose an agent first.')
    if (page.tooOld()) return
    const still = asked()
    try {
      const { notices } = await page.call(target, { op: 'run', line: `/workspace ${action}` })
      if (target !== page.target) return
      if (action === 'pick') page.checkPicker(target, still)
      for (const note of notices) page.notice(note)
      refresh(still)
    } catch (reason) { if (target === page.target) page.notice(reason.text) }
  }
  return { mark, hearPrefix() { panel?.prefix() }, commands: [
    ['w', 'choose a workspace', 'pick'], ['W', 'return to this Rig', 'local'],
    ['{', 'previous workspace', 'prev'], ['}', 'next workspace', 'next'],
  ].map(([key, name, action]) => ({ key, name, group: 'Workspaces', does: () => run(action) })) }
}
