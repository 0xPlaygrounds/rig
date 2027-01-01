// node tab/guard.js firefox | chrome
// Who else can reach the server of the tab: other programs on this machine, and
// other pages in the same browser. Each must be turned away for its own reason.
import { createServer, request } from 'node:http'
import { openTab } from '../drivers/tab.js'

const open = openTab(process.argv[2] ?? 'firefox')
const files = { 'index.html': '<p>secret interface<script type="module" src="app.js"></script>', 'app.js': 'rig.listen(() => {})' }
await open(files)
const { server: { origin, token }, context } = await open.tab()
const port = new URL(origin).port
const ask = (path, headers = {}, method = 'GET') => new Promise((resolve, reject) => {
  const asked = request({ host: '127.0.0.1', port, path, method, headers: { host: `127.0.0.1:${port}`, ...headers } }, response => { response.destroy(); resolve(response.statusCode) })
  asked.on('error', reject)
  asked.end(method === 'POST' ? '[]' : undefined)
})
const own = { 'x-rig-token': token, 'sec-fetch-site': 'same-origin' }
const results = {
  'a program without the token': await ask('/news', { 'sec-fetch-site': 'same-origin' }) === 403,
  'a program with a wrong token': await ask('/say', { ...own, 'x-rig-token': '0'.repeat(64) }, 'POST') === 403,
  'a name pointed at this machine': await ask('/say', { ...own, host: `evil.example:${port}` }, 'POST') === 421,
  'another origin that has the token': await ask('/say', { ...own, origin: 'http://127.0.0.1:1' }, 'POST') === 403,
  'a frame, which has no origin': await ask('/say', { ...own, origin: 'null' }, 'POST') === 403,
  'a version whose address is guessed': await ask('/index.html', { host: `v${'0'.repeat(32)}.localhost:${port}` }) === 421,
  'the tab itself, for comparison, is let in': await ask('/say', { ...own, origin }, 'POST') === 200,
}

// A page of another site in the same browser.
const evil = createServer((_, response) => { response.writeHead(200, { 'content-type': 'text/html' }); response.end('<p>evil') })
await new Promise(resolve => evil.listen(0, '127.0.0.1', resolve))
const page = await context.newPage()
await page.goto(`http://evil.localhost:${evil.address().port}/`)
Object.assign(results, await page.evaluate(async ({ origin, token }) => {
  const reads = async (path, options) => { try { const answer = await fetch(`${origin}${path}`, options); return answer.type !== 'opaque' && answer.ok } catch { return false } }
  return {
    'another page reading the tab': !await reads('/'),
    'another page reading the news, with the token': !await reads('/news', { headers: { 'x-rig-token': token } }),
    'another page speaking for the person, with the token': !await reads('/say', { method: 'POST', headers: { 'x-rig-token': token }, body: '[]' }),
    'what is kept for the tab': sessionStorage.getItem('token') === null,
  }
}, { origin, token }))
await page.evaluate(src => { document.body.append(Object.assign(document.createElement('iframe'), { src })) }, `${origin}/`)
await new Promise(resolve => setTimeout(resolve, 2000))
const titles = await Promise.all(page.frames().slice(1).map(frame => Promise.race([frame.title().catch(() => ''), new Promise(resolve => setTimeout(resolve, 2000, ''))])))
results['another page framing the tab, to have it clicked'] = !titles.includes('Rig')
const wrong = Object.entries(results).filter(([, right]) => !right)
for (const [name, right] of Object.entries(results)) console.log(`${right ? 'ok   ' : 'WRONG'} ${name}`)
await open.end()
process.exit(wrong.length ? 1 : 0)
