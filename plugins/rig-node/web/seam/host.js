// The page's one way out, put before its own scripts by whichever shell serves
// it. Adapted from plugins/rig-servo/shell/src/host.js of PR 3951. It needs
// only that the shell answers a request to `rig`, so no engine's own bridge.
(() => {
  const door = new URL('rig', document.currentScript.src).href
  let sent = Promise.resolve()
  let hear = null
  // In order: a draft must not overtake the prompt that empties it.
  const send = message => {
    const headers = { 'x-rig': encodeURIComponent(JSON.stringify(message)) }
    sent = sent.then(() => fetch(door, { method: 'POST', headers })).catch(() => {})
  }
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
})()
