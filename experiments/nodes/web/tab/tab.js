// The page of the tab, which no agent edits. It holds the token, shows versions
// of the interface in frames that can reach neither it nor the network, and
// passes JSON between them and Rig.

// In the fragment no server and no log sees it. Kept for a reload of this tab.
const token = new URLSearchParams(location.hash.slice(1)).get('token') ?? sessionStorage.getItem('token') ?? ''
sessionStorage.setItem('token', token)
history.replaceState(null, '', location.pathname)
const headers = { 'x-rig-token': token }

const queue = []
let sending = false
/** In order: a draft must not overtake the prompt that empties it. */
async function say(message) {
  queue.push(message)
  if (sending) return
  sending = true
  try { while (queue.length) await fetch('say', { method: 'POST', headers, body: JSON.stringify(queue.splice(0)) }) } finally { sending = false }
}

/** By the number of the version: its frame, and the port to it once it asked for one. */
const frames = new Map()
addEventListener('message', ({ source, data }) => {
  const [id, entry] = [...frames].find(([, { frame }]) => frame.contentWindow === source) ?? []
  if (!entry || entry.port || data !== 'rig') return
  const { port1, port2 } = new MessageChannel()
  entry.port = port1
  port1.onmessage = ({ data }) => say({ frame: id, action: data })
  source.postMessage('rig', '*', [port2]) // a sandboxed frame has no origin to name
})

const change = document.getElementById('change')
change.onclick = () => { change.hidden = true; say({ frame: 0, action: { t: 'pressed' } }) }

const acts = {
  open({ id, src }) {
    const frame = document.createElement('iframe')
    frame.setAttribute('sandbox', 'allow-scripts')
    frame.title = 'Interface'
    frame.src = src
    frames.set(id, { frame, port: null })
    document.body.append(frame)
  },
  tell({ id, messages }) { frames.get(id)?.port?.postMessage(messages) },
  /** A word to the trusted part of a frame. */
  pass({ id, message }) { frames.get(id)?.port?.postMessage(message) },
  /** Offers the person to change to the new version now. */
  offer({ ready }) { change.hidden = !ready },
  show({ id }) {
    for (const [key, { frame }] of frames) frame.className = key === id ? 'shown' : ''
    frames.get(id)?.frame.focus()
    frames.get(id)?.port?.postMessage({ t: 'front' })
    requestAnimationFrame(() => say({ frame: id, action: { t: 'shown', at: Date.now() } }))
  },
  close({ id }) {
    frames.get(id)?.frame.remove()
    frames.delete(id)
  },
}

// What a person does is for a frame. That it came here instead is worth knowing.
for (const kind of ['mousedown', 'keydown']) addEventListener(kind, ({ isTrusted, target }) => { if (isTrusted && target !== change) say({ frame: 0, action: { t: 'input', kind, at: Date.now() } }) }, true)

const news = await fetch('news', { headers })
if (!news.ok) document.body.textContent = 'This address is not valid any more. Open Rig again.'
else {
  const reader = news.body.pipeThrough(new TextDecoderStream()).getReader()
  let rest = ''
  for (let part; !(part = await reader.read()).done;) {
    const lines = (rest + part.value).split('\n')
    rest = lines.pop()
    for (const line of lines) { const message = JSON.parse(line); acts[message.t](message) }
  }
  document.body.textContent = 'Rig has ended.'
}
