// node check.js <file> <folder of the page>
// A tab in Firefox, as `rig node open` opens it by <file>, over a real session.
// A line of JSON on stdin is the next <file>, for each one asked for with `more`.
import { readFile, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'
import { firefox } from 'playwright'
import { broken, good } from './traces/edits.js'
import { sleep } from './seam/play.js'

const [file, folder] = process.argv.slice(2)
const lines = createInterface({ input: process.stdin })[Symbol.asyncIterator]()
const more = async () => { console.log('more'); return JSON.parse((await lines.next()).value) }
const browser = await firefox.launch()
const context = await browser.newContext({ viewport: { width: 1000, height: 700 } })
const until = async (what, holds) => {
  for (const end = Date.now() + 20_000; ; await sleep(50)) {
    if (await holds().catch(() => false)) return console.log(`ok    ${what}`)
    if (Date.now() > end) throw new Error(what)
  }
}
const url = async path => /url=([^"]+)"/.exec(await readFile(path, 'utf8'))[1]
const used = tab => tab.frameLocator('iframe.shown')
const bar = tab => tab.locator('#bar')

let failed = null
try {
  const address = await url(file)
  const tab = await context.newPage()
  await tab.goto(pathToFileURL(file).href)
  await until('the tab shows the agent', async () => await used(tab).locator('#agents button').count() > 0)
  await until('the code left the address', async () => !tab.url().includes('code'))
  await used(tab).locator('#agents button').first().click()
  await used(tab).locator('#input').fill('go')
  await used(tab).locator('#input').press('Enter')
  await until('a message is answered', async () => (await used(tab).locator('#log').innerText()).includes('finished'))
  await until('and is there once', async () => await used(tab).locator('#log .user').count() === 1 && await used(tab).locator('#pending > *').count() === 0)

  // What an agent makes of the page. First one that is broken, then a good one.
  const shipped = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js'].map(async name => [name, await readFile(new URL(`ui/${name}`, import.meta.url), 'utf8')])))
  const verdict = () => readFile(`${folder}/../page-verdict.txt`, 'utf8')
  // An edit is looked at once it rests, so a little after it was written.
  for (const name of ['throws at start', 'sends twice', 'loses the draft', 'asks another site', 'is covered']) {
    const before = await verdict().catch(() => '')
    await Promise.all(Object.entries(broken[name](shipped)).map(([file, text]) => writeFile(`${folder}/${file}`, text)))
    await until(`refused: ${name}`, async () => { const now = await verdict(); return now !== before && !now.includes('It works') && !now.includes('Not checked yet') })
    if (await bar(tab).isVisible()) throw new Error(`${name} was offered`)
  }
  // One that says more than a person could, once it is in use. It passes the check.
  await writeFile(`${folder}/style.css`, shipped['style.css'])
  await writeFile(`${folder}/app.js`, `${shipped['app.js']}\nif (location.search !== '?trial') setTimeout(() => { for (let i = 0; i < 2000; i++) rig.send({ t: 'place', target: 'k', at: '' }) }, 1000)`)
  await until('a flood is offered', async () => (await bar(tab).innerText()).includes('new version'))
  await bar(tab).getByRole('button').click()
  await until('and taken out again', async () => !(await readFile(`${folder}/../page-used/app.js`, 'utf8').catch(() => '')).includes('i < 2000') && await used(tab).locator('#agents button').count() > 0)
  await used(tab).locator('#input').fill('half a thought')
  await Promise.all(Object.entries(good['other colors'](shipped)).map(([file, text]) => writeFile(`${folder}/${file}`, text)))
  await until('a good one is offered', async () => (await bar(tab).innerText()).includes('new version'))
  const color = () => used(tab).locator('body').evaluate(body => getComputedStyle(body).backgroundColor)
  if (await color() === 'rgb(255, 255, 255)') throw new Error('It changed by itself')
  await used(tab).locator('#input').evaluate(box => box.setSelectionRange(4, 4))
  await bar(tab).getByRole('button').click()
  await until('it changes at a click', async () => await color() === 'rgb(255, 255, 255)')
  await until('what was typed is still there', async () => await used(tab).locator('#input').inputValue() === 'half a thought')
  await until('and the cursor', async () => await used(tab).locator('#input').evaluate(box => box.selectionStart === 4 && document.activeElement === box))
  await writeFile(`${folder}/app.js`, `if (location.search !== '?trial') throw new Error('only in use')\n${shipped['app.js']}`)
  await until('one that fails later is offered', async () => (await bar(tab).innerText()).includes('new version'))
  // It is not in use, so loading the tab anew opens the one that is.
  await tab.reload()
  await until('the one in use is opened anew', async () => await color() === 'rgb(255, 255, 255)')
  await until('and the other is offered again', async () => (await bar(tab).innerText()).includes('new version'))
  await bar(tab).getByRole('button').click()
  await until('the one before is back', async () => (await bar(tab).innerText()).includes('only in use') && await color() === 'rgb(255, 255, 255)')
  await tab.reload()
  await until('both are there after a reload', async () => await color() === 'rgb(255, 255, 255)' && await used(tab).locator('#input').inputValue() === 'half a thought')

  // Another page of the same browser.
  const evil = createServer((_, response) => { response.writeHead(200, { 'content-type': 'text/html' }); response.end('<p>evil') })
  await new Promise(resolve => evil.listen(0, '127.0.0.1', resolve))
  const stranger = await context.newPage()
  await stranger.goto(`http://evil.localhost:${evil.address().port}/`)
  const origin = new URL(address).origin
  const reached = await stranger.evaluate(async origin => {
    const reads = async (path, options) => { try { const answer = await fetch(`${origin}${path}`, options); return answer.type !== 'opaque' && answer.ok } catch { return false } }
    return [await reads('/'), await reads('/news'), await reads('/hello', { method: 'POST', body: JSON.stringify({ word: 'x'.repeat(64) }) }), await reads('/say', { method: 'POST', body: '[]' }), localStorage.getItem('key') !== null]
  }, origin)
  if (reached.includes(true)) throw new Error(`another page reached it: ${reached}`)
  await stranger.evaluate(src => { document.body.append(Object.assign(document.createElement('iframe'), { src })) }, `${origin}/`)
  await sleep(1000)
  if (await stranger.frameLocator('iframe').locator('iframe').count().catch(() => 0)) throw new Error('another page framed it')
  console.log('ok    another page reaches nothing')
  evil.close()

  // The same code again, in a browser that has no key.
  const fresh = await browser.newContext()
  const again = await fresh.newPage()
  await again.goto(address)
  await until('a code works once', async () => (await bar(again).innerText()).includes('not connected'))

  const second = await context.newPage()
  await second.goto(pathToFileURL(await more()).href)
  await until('a newer tab has the agents', async () => await used(second).locator('#agents button').count() > 0)
  await until('the older one says so', async () => (await bar(tab).innerText()).includes('newer tab'))
} catch (error) { failed = error }
await rm(folder, { recursive: true, force: true })
await browser.close()
if (failed) console.log(`WRONG ${failed.stack}`)
process.exit(failed ? 1 : 0)
