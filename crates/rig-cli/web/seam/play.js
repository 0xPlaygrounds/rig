// Plays a trace to a client through any driver, and throws at the first thing
// it does wrong. A driver is the whole of what an engine has to offer:
//
//   open(files) -> page     a fresh client that said it is ready
//   page.tell(messages)     resolves once taken, rejects if it threw or hung
//   page.count(word)        { there, seen }: laid out at all, and readable now
//   page.press(words)       activates the control labelled with all of them
//   page.write(text)        types into the message box
//   page.enter()            presses Enter there
//   page.box()              what the message box holds
//   page.key(chord)         presses keys such as Alt+ArrowDown
//   page.settle()           resolves once all it asked for so far is in `said`
//   page.said               the actions it asked for, oldest first
//   page.fault()            throws if it reported an error
//   page.close()            ends it, also while it hangs

/** Whether two values are the same as JSON, in whatever order their keys are. */
function isDeepStrictEqual(one, other) {
  if (Object(one) !== one || Object(other) !== other) return one === other
  const [keys, others] = [Object.keys(one), Object.keys(other)]
  return Array.isArray(one) === Array.isArray(other) && keys.length === others.length && keys.every(key => Object.hasOwn(other, key) && isDeepStrictEqual(one[key], other[key]))
}

export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

/** `promise`, or a rejection saying `why` after `ms`. */
export function within(ms, promise, why) {
  let timer
  const late = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${why} (${ms} ms)`)), ms) })
  return Promise.race([promise, late]).finally(() => clearTimeout(timer))
}

const PATIENCE = 2000
/** How long something that must not happen has to happen, once at the end of a trace. */
const QUIET = 250

/** `value` with each $word made one that no client can know beforehand. */
function seeded(value, seed) {
  if (typeof value === 'string') return value.replace(/\$([a-z]+)/g, `$1x${seed}`)
  if (Array.isArray(value)) return value.map(item => seeded(item, seed))
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, seeded(item, seed)]))
  return value
}

async function until(page, done, why) {
  for (const end = performance.now() + PATIENCE; ;) {
    page.fault()
    if (await done()) return
    if (performance.now() > end) throw new Error(await why())
    await sleep(20)
  }
}

const asked = page => page.said.filter(({ t }) => t !== 'draft' && t !== 'place')

const act = {
  tell: (page, messages) => page.tell(messages),
  press: (page, words) => page.press(words),
  key: (page, chord) => page.key(chord),
  write: (page, text) => page.write(text),
  enter: page => page.enter(),
  shows: (page, word) => until(page, async () => (await page.count(word)).seen > 0, () => `${word} cannot be read`),
  once: (page, word) => until(page, async () => isDeepStrictEqual(await page.count(word), { there: 1, seen: 1 }),
    async () => `${word} should be there once: ${JSON.stringify(await page.count(word))}`),
  hides: (page, word) => until(page, async () => (await page.count(word)).there === 0, () => `${word} is still there`),
  box: (page, text) => until(page, async () => await page.box() === text, async () => `The message box holds ${JSON.stringify(await page.box())}, not ${JSON.stringify(text)}`),
  // Where the cursor is in it, as `at`, is up to the page.
  drafted: (page, { target, text }) => until(page, () => { const last = page.said.findLast(({ t }) => t === 'draft'); return last?.target === target && last.text === text }, () => `The draft ${JSON.stringify(draft)} was not kept`),
  /** Exactly these actions since the last look, so neither one twice nor one elsewhere. */
  async sent(page, wanted) {
    const same = () => isDeepStrictEqual(asked(page), wanted)
    await until(page, () => asked(page).length >= wanted.length, () => `Asked for ${JSON.stringify(asked(page))}, not ${JSON.stringify(wanted)}`)
    await page.settle()
    page.fault()
    if (!same()) throw new Error(`Asked for ${JSON.stringify(asked(page))}, not ${JSON.stringify(wanted)}`)
    page.said.length = 0
  },
}

async function play(steps, page, seed) {
  for (const [i, step] of seeded(steps, seed).entries()) {
    const [[name, value]] = Object.entries(step)
    if (!act[name]) throw new Error(`A trace has no step ${name}`)
    try { await act[name](page, value) } catch (error) { throw new Error(`step ${i + 1}, ${name}: ${error.message}`) }
  }
  const counted = steps.some(step => 'sent' in step)
  if (counted) await sleep(QUIET)
  else await page.settle()
  page.fault()
  if (counted && asked(page).length) throw new Error(`at the end: Asked for ${JSON.stringify(asked(page))} too`)
}

/** What is wrong with a client that plays these traces, each in a page of its own and all at once. `null` if nothing is. */
export async function rehearse(open, traces, seed) {
  const whys = await Promise.all(Object.entries(traces).map(async ([name, steps]) => {
    let page
    try {
      page = await open()
      await play(steps, page, seed)
      return null
    } catch (error) { return `${name}, ${error.message.split('\n')[0]}` } finally { await page?.close() }
  }))
  return whys.find(why => why !== null) ?? null
}
