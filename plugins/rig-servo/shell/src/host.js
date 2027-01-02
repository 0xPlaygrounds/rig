// The one way out of the page. The shell puts this script first in every page
// it serves. It gives the page `rig`, and tells the shell of its errors.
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
  addEventListener('error', event => report(event.message
    ? `${event.message} (${event.filename}:${event.lineno}:${event.colno})`
    : `Could not load ${event.target?.src || event.target?.href}`), true)
  addEventListener('unhandledrejection', ({ reason }) => report(`Unhandled rejection: ${reason?.stack || reason}`))
  Object.defineProperty(window, 'rig', { value: Object.freeze({
    /** Calls `listener` with each list of messages, and says the page is ready. */
    listen(listener) { hear = listener; send({ t: 'ready' }) },
    /** Asks Rig for an action. */
    send,
  }) })
  Object.defineProperty(window, '__take', { value(messages) {
    if (typeof hear !== 'function') throw new Error('The page did not call rig.listen')
    hear(JSON.parse(messages))
  } })
})()
