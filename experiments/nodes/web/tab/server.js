// Serves the tab on this machine alone, and the versions of the interface to
// its frames. Who may speak to Rig: a page of our own origin that knows the
// token. Who may read a version: who knows its address, which is as secret.
import { randomBytes, timingSafeEqual } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { createServer } from 'node:http'

const OURS = { '/': ['index.html', 'text/html'], '/tab.js': ['tab.js', 'text/javascript'], '/tab.css': ['tab.css', 'text/css'] }
const TYPES = { html: 'text/html', js: 'text/javascript', css: 'text/css' }
const LARGEST = 4 * 1024 * 1024
const same = (a, b) => a.length === b.length && timingSafeEqual(a, b)

/**
 * `heard({ frame, action })` gets what a version says. Resolves to the address to open and the ways to the tab:
 * `add(files)` gives a version its address, and `say(message)` is one of the acts of tab.js.
 */
export async function serveTab({ heard }) {
  const token = randomBytes(32).toString('hex')
  const ours = Object.fromEntries(await Promise.all(Object.entries(OURS).map(async ([path, [name, type]]) => [path, { type, body: await readFile(new URL(name, import.meta.url)) }])))
  const frame = await readFile(new URL('frame.js', import.meta.url), 'utf8')
  /** By host name. Each is a site of its own to a browser, which then gives it a process of its own. */
  const versions = new Map()
  const waiting = []
  let news = null
  const { promise: connected, resolve: connect } = Promise.withResolvers()
  let origin, port

  function answer(request, response) {
    const { host = '', origin: from } = request.headers
    const end = (status, type, body, more) => {
      response.writeHead(status, { 'content-type': `${type}; charset=utf-8`, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff', 'referrer-policy': 'no-referrer', 'cross-origin-resource-policy': 'same-origin', ...more })
      response.end(body)
    }
    const no = (status, why) => end(status, 'text/plain', why)
    const path = request.url

    const version = versions.get(host)
    if (version) {
      const at = `http://${host}`
      const name = path.slice(1)
      const body = name === 'frame.js' ? frame : version.get(name)
      if (request.method !== 'GET' || body === undefined) return no(404, 'There is no such file')
      // No 'self': in a sandbox that is nobody.
      const policy = `sandbox allow-scripts; default-src 'none'; script-src ${at}; style-src ${at} 'unsafe-inline'; img-src ${at} data:; font-src ${at}; base-uri 'none'; form-action 'none'; frame-ancestors ${origin}`
      return end(200, TYPES[name.split('.').at(-1)] ?? 'application/octet-stream', name.endsWith('.html') ? `<!doctype html><script src="frame.js"></script>${body}` : body,
        // Modules are asked for by a page without an origin.
        { 'content-security-policy': policy, 'access-control-allow-origin': '*', 'cross-origin-resource-policy': 'cross-origin' })
    }
    // A name that somebody pointed at this machine is not ours.
    if (host !== `127.0.0.1:${port}`) return no(421, 'This address is not served here')
    if (request.method === 'GET' && Object.hasOwn(ours, path)) {
      const { type, body } = ours[path]
      return end(200, type, body, { 'content-security-policy': `default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-src http://*.localhost:${port}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`, 'cross-origin-opener-policy': 'same-origin' })
    }
    // A browser says where a request comes from unless it is a GET of the same origin.
    if (from !== undefined ? from !== origin : request.headers['sec-fetch-site'] !== 'same-origin') return no(403, 'Not from there')
    if (!same(Buffer.from(String(request.headers['x-rig-token'] ?? '')), Buffer.from(token))) return no(403, 'Not allowed')
    if (request.method === 'GET' && path === '/news') {
      news?.end() // the last tab that was opened is the one in use
      news = response
      response.on('close', () => { if (news === response) news = null })
      response.writeHead(200, { 'content-type': 'application/x-ndjson', 'cache-control': 'no-store' })
      response.flushHeaders()
      for (const line of waiting.splice(0)) response.write(line)
      connect()
      return
    }
    if (request.method === 'POST' && path === '/say') {
      const parts = []
      let size = 0
      request.on('data', part => { size += part.length; if (size > LARGEST) request.destroy(); else parts.push(part) })
      request.on('end', () => {
        let said
        try { said = JSON.parse(Buffer.concat(parts)) } catch { return no(400, 'Not JSON') }
        if (!Array.isArray(said)) return no(400, 'Not a list')
        end(200, 'text/plain', '')
        for (const message of said) heard(message)
      })
      return
    }
    no(404, 'There is no such file')
  }

  const server = createServer(answer)
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve) })
  port = server.address().port
  origin = `http://127.0.0.1:${port}`
  return {
    /** Resolves once a tab listens. */
    connected,
    origin, token, address: `${origin}/#token=${token}`,
    say(message) { const line = `${JSON.stringify(message)}\n`; if (news) news.write(line); else waiting.push(line) },
    /** `files` may still get more. */
    add(files) {
      const host = `v${randomBytes(16).toString('hex')}.localhost:${port}`
      versions.set(host, files)
      return { src: `http://${host}/index.html`, forget: () => versions.delete(host) }
    },
    close() { news?.end(); server.close(); server.closeAllConnections() },
  }
}
