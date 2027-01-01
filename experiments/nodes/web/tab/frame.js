// What seam/host.js is in a window of our own: the page's one way out, here the
// port its tab gives it. Its policy lets it connect to nothing at all.
(() => {
  let port = null
  const early = []
  let hear = null
  // Until it is in front it takes no keys: a page that begins with its cursor in
  // the text box would take them from the one in which the person types.
  const focus = HTMLElement.prototype.focus
  let front = false
  let wanted = null
  HTMLElement.prototype.focus = function (...how) { if (front) focus.apply(this, how); else wanted = this }
  const box = () => document.activeElement?.localName === 'textarea' ? document.activeElement : document.querySelector('textarea')
  const post = message => { if (port) port.postMessage(message); else early.push(message) }
  addEventListener('message', event => {
    if (event.source !== parent || port || event.data !== 'rig') return
    event.stopImmediatePropagation()
    port = event.ports[0]
    port.onmessage = ({ data }) => {
      if (data.t === 'front') { front = true; if (wanted) focus.call(wanted); wanted = null; return }
      if (data.t === 'cursor') return post({ t: 'cursor', at: box()?.selectionStart === undefined ? null : [box().selectionStart, box().selectionEnd] })
      if (data.t === 'point') { if (data.at) box()?.setSelectionRange?.(...data.at); return }
      if (data.t === 'draw') return requestAnimationFrame(() => requestAnimationFrame(() => post({ t: 'drawn' })))
      try { window.__take(data); post({ t: 'took' }) } catch (error) { post({ t: 'error', why: String(error?.stack ?? error).slice(0, 2000) }) }
    }
    for (const message of early.splice(0)) port.postMessage(message)
  })
  // That a person does something here, and nothing of what: a page is not replaced under their hands.
  for (const kind of ['mousedown', 'mouseup', 'keydown', 'wheel', 'compositionstart', 'compositionend']) addEventListener(kind, ({ isTrusted }) => { if (isTrusted) post({ t: 'input', kind, at: Date.now() }) }, { capture: true, passive: true })
  // A copy, as a door of JSON would make.
  const send = message => post(JSON.parse(JSON.stringify(message)))
  const report = why => send({ t: 'error', why: String(why).slice(0, 2000) })
  // That one is no fault: the rest is observed a frame later.
  addEventListener('error', event => /^ResizeObserver loop/.test(event.message) || report(event.message
    ? `${event.message} (${event.filename}:${event.lineno})`
    : `Could not load ${event.target?.src || event.target?.href}`), true)
  addEventListener('unhandledrejection', ({ reason }) => report(`Unhandled rejection: ${reason?.stack || reason}`))
  addEventListener('securitypolicyviolation', event => report(`${event.violatedDirective} does not allow ${event.blockedURI}`))
  Object.defineProperty(window, 'rig', { value: Object.freeze({
    listen(listener) { hear = listener; send({ t: 'ready' }) },
    send,
  }) })
  Object.defineProperty(window, '__take', { value(messages) {
    if (typeof hear !== 'function') throw new Error('The page did not call rig.listen')
    hear(JSON.parse(messages))
  } })
  parent.postMessage('rig', '*')
})()
