// A whole client: the trusted half, the page in use, and the way a new page
// takes its place. A test that wants to know what a person sees asks here, and
// the answer is read from the page, never from what the page was told.
import { createHash } from 'node:crypto'
import { openShell } from './seam/shell.js'

/** How long nobody did anything in a page that is replaced, in ms. */
const PAUSE = 400
/** The same for a change at rest, and how long it is waited for before the person is asked. */
const REST = 2000
const OFFER = 5000

const digest = files => createHash('sha256').update(JSON.stringify(Object.entries(files).sort(([a], [b]) => a < b ? -1 : 1))).digest('hex')

/**
 * `open(files)` is a driver's, `rehearse(files)` resolves to { why }. Rejects if the first files fail too.
 *
 *   offer(files)   rehearses them, and shows them if they pass. Resolves to what was wrong, or null
 *   goBack()       shows the last version before this one, as when this one hangs
 *   evidence       [{ digest, why, shown }]: every version tried, oldest first
 *   step()         lets what the page asked for and what the nodes say pass once
 *   `every` ms, if given, it also asks the nodes by itself
 *   `way` is how one page takes the place of another: 'at rest', 'handed over' or 'at once'
 *   screen()       { digest, readable, laid }: the version in use, what can be read now, and all there is to scroll to
 *   page()         the page in use, for input as a person gives it
 */
export async function openClient({ grants, call, status, newId, open, files, rehearse, every, way = 'at rest' }) {
  let page = null
  let told = Promise.resolve()
  let problem = null
  const good = []
  const evidence = []
  const tell = (to, messages) => { told = told.then(() => to.tell(messages)).catch(error => { if (to === page) problem ??= error }) }
  const shell = openShell({ grants, call, status, newId, tell: messages => { if (page) tell(page, messages) } })
  const hear = from => from.said.splice(0).map(action => shell.asked(action))

  /** A page takes a draft only with another conversation, so that nothing told late undoes what was typed. */
  const anew = () => [{ t: 'chat', target: null, draft: '', items: [], pending: [] }, ...shell.all()]

  /**
   * Puts `next` in front of `old` when the person pauses. Until then `old` has the keys. It goes once it has worked
   * through all that was on its way to it, and what that changed is given to `next`.
   */
  async function handOver(old, next) {
    let before
    for (let inputs = -1; inputs !== old.inputs.length;) {
      await old.idle(PAUSE)
      inputs = old.inputs.length
      await told
      hear(old)
      before = shell.draft(shell.shown())
      await next.tell(anew())
      await next.drawn()
      next.fault()
    }
    page = next
    await next.front()
    await old.drawn().catch(() => {}) // one that hangs has no more to say
    const key = shell.shown()
    const last = old.said.findLast(({ t, target }) => t === 'draft' && target === key)?.text
    hear({ said: old.said.splice(0).filter(({ t }) => t !== 'draft' && t !== 'place') })
    if (last === undefined || last === before) return
    await next.idle(PAUSE)
    hear(next)
    const typed = shell.draft(key)
    await shell.asked({ t: 'draft', target: key, text: last + (typed.startsWith(before) ? typed.slice(before.length) : '') })
    await next.tell(anew())
  }

  /**
   * Changes to `version` when the person rests, or when they press the button that comes if they do not. Then what they
   * typed, where the cursor is and where they read go with them.
   */
  async function atRest(old, version) {
    const button = open.ask(OFFER)
    let next
    try {
      for (let pressed = false; ;) {
        pressed ||= await Promise.race([old.idle(REST).then(() => false), button.pressed.then(() => true)])
        const inputs = old.inputs.length
        next ??= await open.beside(version.files)
        await told
        const cursor = await old.cursor()
        hear(old)
        await next.tell(anew())
        await next.drawn()
        next.fault()
        if (!pressed && old.inputs.length !== inputs) continue
        page = next
        await next.front()
        next.point(cursor)
        return next
      }
    } catch (error) {
      if (page === next) { page = old; await old.front() }
      await next?.close()
      throw error
    } finally { await button.done() }
  }

  /** Opens `version` beside the page in use, and lets that one go only once the new one took everything. */
  async function swap(version, gently = true) {
    const old = page
    const how = gently && old && open.beside ? way : 'at once'
    const next = how === 'at rest' ? await atRest(old, version) : await (how === 'handed over' ? open.beside : open)(version.files)
    try {
      if (how === 'handed over') await handOver(old, next)
      else if (how === 'at once') {
        await told
        if (old) hear(old) // what it asked for last, before the new one is told
        await next.tell(shell.all())
        next.fault()
        // Once more, as the state may have moved while it was told.
        page = next
      }
    } catch (error) {
      if (page === next) { page = old; await old?.front?.() }
      await next.close()
      throw error
    }
    problem = null
    tell(next, shell.all())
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

  const stop = every ? shell.run(every) : () => {}

  return {
    shell, offer, evidence,
    page: () => page,
    goBack: () => alone(async () => {
      if (good.length < 2) throw new Error('There is no version before this one')
      const bad = good.pop()
      told = Promise.resolve() // what the old page has not taken, it never will
      try { await swap(good.at(-1), false) } catch (error) { good.push(bad); throw error }
    }),
    async step() {
      await Promise.all(hear(page))
      await shell.round()
      await told
      if (problem) throw problem
      page.fault()
    },
    screen: async () => ({ digest: good.at(-1).entry.digest, ...await page.screen() }),
    close: () => { stop(); return alone(() => page.close()) },
  }
}
