// The owner decides which plugins are installed. Their renderers run there, never in this page.
export function presentation(page) {
  let target, dialog
  function apply({ status = true, hints = true, animate = true }) {
    const line = page.$('status')
    line.classList.toggle('still', !animate)
    line.classList.toggle('no-status', !status)
    page.$('hints').classList.toggle('not-shown', !hints)
  }
  function mark() {
    page.$('doing').classList.toggle('active', !!page.agent?.busy)
    if (target === page.target) return
    target = page.target
    dialog?.close()
    apply({})
    if (!target || !page.call) return
    const asked = target
    page.call(asked, { op: 'presentation' }).then(result => {
      if (asked === page.target) apply(result)
    }, () => {})
  }
  function transcript() {
    if (!target || !page.call) return
    const asked = target
    dialog?.close()
    const root = dialog = document.createElement('dialog')
    root.className = 'plugin-transcript'
    const output = document.createElement('pre')
    const close = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Esc close', onclick: () => root.close() })
    const read = async () => {
      refresh.disabled = true
      const width = Math.floor(output.clientWidth / (parseFloat(getComputedStyle(output).fontSize) * 0.6))
      try {
        const { lines, omitted } = await page.call(asked, { op: 'presentation', width })
        output.textContent = (omitted ? `[${omitted} earlier lines omitted]\n` : '') + lines.join('\n')
        output.scrollTop = output.scrollHeight
      } catch (error) { output.textContent = error.text }
      refresh.disabled = false
    }
    const refresh = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Refresh', onclick: read })
    root.append('Plugin transcript · ', refresh, ' · ', close, output)
    root.onclose = () => {
      root.remove()
      if (dialog === root) { dialog = null; page.line?.focus() }
    }
    document.body.append(root)
    root.showModal()
    read()
  }
  return { mark, commands: [{ name: 'plugin transcript', group: 'Rig', does: transcript }] }
}
