// node drivers/smoke.js chrome servo tab
// Whether a key and a click of each driver arrive in its page. Takes seconds,
// and names those that work to the steps of the workflow that take minutes.
import { appendFile, readFile } from 'node:fs/promises'
import { within } from '../seam/play.js'
import { traces } from '../traces/traces.js'
import { engineOf } from './engine.js'

const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`../ui/${name}`, import.meta.url), 'utf8')])))
const works = []
for (const name of process.argv.slice(2)) {
  const from = performance.now()
  let page, open
  try {
    open = await engineOf(name)
    page = await within(60_000, open(files), 'It did not open')
    await page.tell(traces.switch[0].tell)
    await page.write('key')
    await page.settle()
    const box = await page.box()
    if (box !== 'key' || !page.said.some(({ t, text }) => t === 'draft' && text === 'key')) throw new Error(`typed key, and the box holds ${JSON.stringify(box)}`)
    await page.press(['den', 'main'])
    await page.settle()
    if (!page.said.some(({ t, target }) => t === 'show' && target === 'k2')) throw new Error('a click on an agent asked for nothing')
    page.fault()
    works.push(name)
    console.log(`ok    ${name}: a key and a click arrive (${Math.round(performance.now() - from)} ms)`)
  } catch (error) { console.log(`WRONG ${name}: ${error.message}`) } finally {
    await page?.close()
    await open?.end?.()
  }
}
if (process.env.GITHUB_OUTPUT) await appendFile(process.env.GITHUB_OUTPUT, `engines=${works.join(',')}\n`)
process.exit(works.length === process.argv.length - 2 ? 0 : 1)
