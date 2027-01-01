// Whether a client may be shown: it meets every trace, each in a page of its
// own and all at once.
import { play } from './play.js'

/** { why, ms }: what is wrong with `files`, or null. */
export async function rehearse(open, files, set, seed) {
  const from = performance.now()
  const together = open.together ?? (run => run(open))
  const whys = await together(open => Promise.all(Object.entries(set).map(async ([name, steps]) => {
    let page
    try {
      page = await open(files)
      await play(steps, page, seed)
      return null
    } catch (error) { return `${name}, ${error.message.split('\n')[0]}` } finally { await page?.close() }
  })))
  return { why: whys.find(why => why !== null) ?? null, ms: Math.round(performance.now() - from) }
}
