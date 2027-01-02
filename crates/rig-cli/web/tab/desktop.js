// Only the tab sees the desktop of its current agent. A new view starts with
// no pixels and no cursor, even on returning to the same agent.
const canvas = Object.assign(document.createElement('canvas'), { id: 'desktop', hidden: true, ariaLabel: 'Agent’s virtual desktop' })
document.body.append(canvas)
let target, token, view
let wanted = true

function clear() {
  canvas.hidden = true
  canvas.width = 0
}

async function follow({ signal }, target, token) {
  let after = null
  while (!signal.aborted) {
    try {
      const reply = await fetch('desktop', {
        method: 'POST', headers: { 'x-rig-token': token },
        body: JSON.stringify({ target, after }), signal,
      })
      if (signal.aborted) return
      if (reply.status === 204) continue
      if (reply.status === 403 || reply.status === 404) {
        clear()
        return
      }
      const frame = reply.headers.get('x-rig-frame')
      if (reply.status !== 200 || !frame || reply.headers.get('content-type') !== 'image/png') throw new Error('No picture')
      const pixels = await createImageBitmap(await reply.blob())
      try {
        if (signal.aborted) return
        canvas.width = pixels.width
        canvas.height = pixels.height
        canvas.getContext('2d').drawImage(pixels, 0, 0)
        canvas.hidden = false
        after = frame
      } finally { pixels.close() }
    } catch {
      if (signal.aborted) return
      clear()
      after = null
      await new Promise(done => setTimeout(done, 1000))
    }
  }
}

function stop() {
  view?.abort()
  view = null
  clear()
}
function start() {
  if (view || !wanted || !target || !token || document.visibilityState !== 'visible') return
  const request = view = new AbortController()
  follow(request, target, token).finally(() => { if (view === request) view = null })
}
document.addEventListener('visibilitychange', () => document.hidden ? stop() : start())
addEventListener('pagehide', stop)
addEventListener('pageshow', start)

export const desktop = {
  watch(next, key, messages = []) {
    const changed = target !== next || token !== key
    if (changed) stop()
    target = next
    token = key
    // After a 404 there is no idle poll. A chat including a desktop call can open it again.
    if (changed || messages.some(m => (m.t === 'chat' || m.t === 'rows') && m.target === target && m.rows.some(row => row.call?.tool === 'virtual_desktop'))) start()
  },
  toggle() {
    wanted = !wanted
    if (wanted) start(); else stop()
  },
}
