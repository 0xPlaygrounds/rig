import { createServer } from 'node:http'
import { firefox } from '../../crates/rig-cli/web/drivers/firefox.js'
const ubo = process.argv[2] === 'ubo'
const html = `<!doctype html><script src="watch.js"></script><body><script>/*OWN static*/ 1</script>
<button id=b onclick="/*OWN attr*/">x</button><img src="http://127.0.0.1:1/OWN-static-img.png"><script src="http://127.0.0.1:1/OWN-static.js"></script>
<script type=module src="app.js"></script>`
const watch = `window.seen = []
addEventListener('securitypolicyviolation', e => seen.push(['csp', e.violatedDirective, e.blockedURI, 'src=' + e.sourceFile, e.lineNumber, e.columnNumber, 'sample=' + e.sample, 'doc=' + e.documentURI, 'target=' + (e.target?.nodeName ?? e.target) + ':' + String(e.target?.textContent ?? '').slice(0, 30), 'trusted=' + e.isTrusted]))
addEventListener('error', e => seen.push(['error', e.message, 'file=' + e.filename, e.target?.nodeName, e.target?.src]), true)`
const app = `const put = (tag, more) => document.body.append(Object.assign(document.createElement(tag), more))
put('script', { textContent: '/*OWN inline*/ 1' })
put('img', { src: 'http://127.0.0.1:1/OWN-img.png' })
const d = document.createElement('div'); d.setAttribute('onclick', '/*OWN setattr*/'); document.body.append(d)
const h = document.createElement('div'); h.innerHTML = '<img src=x onerror="/*OWN html*/">'; document.body.append(h)
try { eval('/*OWN eval*/ 1') } catch {}
fetch('http://127.0.0.1:1/OWN-fetch').catch(() => {})
setTimeout(() => put('script', { textContent: '/*OWN later*/ 1' }), 300)
setTimeout(() => null.x, 400)`
const server = createServer((q, r) => {
  const host = q.headers.host, at = `http://${host}`
  const head = { 'access-control-allow-origin': '*', 'cross-origin-resource-policy': 'cross-origin' }
  if (!host.startsWith('v')) { r.writeHead(200, { 'content-type': 'text/html' }); return r.end(`<iframe class=shown sandbox="allow-scripts" src="http://v1.localhost:${server.address().port}/index.html"></iframe>`) }
  head['content-security-policy'] = `sandbox allow-scripts; default-src 'none'; script-src ${at}; style-src ${at} 'unsafe-inline'; img-src ${at} data:; font-src ${at}; base-uri 'none'; form-action 'none'; webrtc 'block'; frame-ancestors http://127.0.0.1:${server.address().port}`
  const [type, body] = { '/index.html': ['text/html', html], '/watch.js': ['text/javascript', watch], '/app.js': ['text/javascript', app] }[q.url] ?? ['text/plain', null]
  r.writeHead(body === null ? 404 : 200, { ...head, 'content-type': type }); r.end(body)
})
await new Promise(done => server.listen(0, '127.0.0.1', done))
const url = `http://127.0.0.1:${server.address().port}/`
const b = await firefox('about:blank')
const show = async what => {
  const tab = await b.open(url)
  await new Promise(done => setTimeout(done, 4000))
  console.log(`== ${what}`)
  for (const one of await tab.inner(() => window.seen)) console.log(JSON.stringify(one))
  console.log('ubo set', await tab.inner(() => window.uboProbe ?? null))
}
await show('no extension')
console.log(JSON.stringify(await b.install(ubo ? process.argv[3] : new URL('ext', import.meta.url).pathname)))
await new Promise(done => setTimeout(done, ubo ? 25000 : 2000))
await show(ubo ? 'uBlock Origin' : 'own extension')
await b.close(); server.close(); process.exit(0)
