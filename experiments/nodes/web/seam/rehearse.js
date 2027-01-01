// Whether a client may be shown: it meets every trace, each time afresh.
import { play } from './play.js'

/** { why, ms }: what is wrong with `files`, or null. */
export async function rehearse(open, files, set, seed) {
  const from = performance.now()
  let why = null
  for (const [name, steps] of Object.entries(set)) {
    let page
    try {
      page = await open(files)
      await play(steps, page, seed)
    } catch (error) { why = `${name}, ${error.message.split('\n')[0]}` } finally { await page?.close() }
    if (why) break
  }
  return { why, ms: Math.round(performance.now() - from) }
}
