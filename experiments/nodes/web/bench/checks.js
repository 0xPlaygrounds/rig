// node bench/checks.js tab | chrome
// Only what must still work in a long chat, without measuring anything.
import { readFile } from 'node:fs/promises'
import { engineOf } from '../drivers/engine.js'
import { daily } from './daily.js'

const name = process.argv[2] ?? 'tab'
const files = Object.fromEntries(await Promise.all(['index.html', 'style.css', 'app.js', 'markdown.js']
  .map(async name => [name, await readFile(new URL(`../ui/${name}`, import.meta.url), 'utf8')])))
const open = await engineOf(name)
const results = await daily(name, open, await engineOf(name, ['--force-renderer-accessibility']), files)
for (const [check, why] of Object.entries(results)) console.log(`${why === null ? 'ok   ' : why.startsWith('not asked') ? '     ' : 'WRONG'} ${check}: ${why ?? 'yes'}`)
await open.end?.()
process.exit(Object.values(results).some(why => why !== null && !why.startsWith('not asked')) ? 1 : 0)
