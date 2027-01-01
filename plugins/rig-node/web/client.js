// A client: the page in use, and the way a new page
// takes its place. A test that wants to know what a person sees asks here, and
// the answer is read from the page, never from what the page was told.
import { createHash } from 'node:crypto'

const digest = files => createHash('sha256').update(JSON.stringify(Object.entries(files).sort(([a], [b]) => a < b ? -1 : 1))).digest('hex')

/**
 * `shell` is what stands between the page and the links: `asked(action)` takes what the page asks for, and
 * `all(take)` calls `take` with everything a new page is told, in order with what comes through `tell`.
 * `open(files)` is a driver's, `rehearse(files)` resolves to { why }. Rejects if the first files fail too.
 *
 *   offer(files)   rehearses them, and shows them if they pass. Resolves to what was wrong, or null
 *   goBack()       shows the last version before this one, as when this one hangs
 *   evidence       [{ digest, why, shown }]: every version tried, oldest first
 *   tell(messages) tells the page in use
 *   step()         hands on what the page asked for, and waits until it took what it was told
 *   screen()       { digest, readable, laid }: the version in use, what can be read now, and all there is to scroll to
 *   page()         the page in use, for input as a person gives it
 */
export async function openClient({ shell, open, files, rehearse }) {
  let page = null
  let told = Promise.resolve()
  let problem = null
  const good = []
  const evidence = []
  const tell = (to, messages) => { told = told.then(() => to.tell(messages)).catch(error => { if (to === page) problem ??= error }) }
  const hear = from => from.said.splice(0).map(action => shell.asked(action))

  /** Opens `version` beside the page in use, and lets that one go only once the new one took everything. */
  async function swap(version) {
    const next = await open(version.files)
    const old = page
    try {
      await told
      if (old) hear(old) // what it asked for last, before the new one is told
      await new Promise((done, fail) => shell.all(messages => next.tell(messages).then(done, fail)))
      next.fault()
    } catch (error) { await next.close(); throw error }
    // Once more, as the state may have moved while it was told.
    await new Promise(done => shell.all(messages => {
      page = next
      problem = null
      tell(next, messages)
      done()
    }))
    version.entry.shown = true
    if (old) { hear(old); await old.close() }
  }

  let busy = Promise.resolve()
  /** One after the other: two changes at once could each close the other's page. */
  const alone = work => { const done = busy.then(work); busy = done.catch(() => {}); return done }

  const offer = given => alone(async () => {
    const files = { ...given } // what is shown is what was tried, also if the giver goes on editing
    const entry = { digest: digest(files), why: null, shown: false }
    evidence.push(entry)
    try {
      entry.why = (await rehearse(files)).why
      if (entry.why !== null) return entry.why
      await swap({ files, entry })
      good.push({ files, entry })
    } catch (error) { entry.why = error.message }
    return entry.why
  })
  const why = await offer(files)
  if (why !== null) throw new Error(`The first version does not work: ${why}`)

  return {
    offer, evidence,
    tell: messages => { if (page) tell(page, messages) },
    page: () => page,
    goBack: () => alone(async () => {
      if (good.length < 2) throw new Error('There is no version before this one')
      const bad = good.pop()
      told = Promise.resolve() // what the old page has not taken, it never will
      try { await swap(good.at(-1)) } catch (error) { good.push(bad); throw error }
    }),
    async step() {
      await page.settle()
      hear(page)
      await told
      if (problem) throw problem
      page.fault()
    },
    screen: async () => ({ digest: good.at(-1).entry.digest, ...await page.screen() }),
    close: () => alone(() => page.close()),
  }
}
