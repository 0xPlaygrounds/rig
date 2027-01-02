// Whom the person writes to. Each agent has a box of its own, and what is typed is for
// the agent whose box it is in. What Rig has fills a box when it is made, and never
// after that. It has no document in it: `make` gives something with a `value`.

export function boxes(make, send) {
  const all = new Map()
  let drafts = {}
  const its = {
    /** Who is in sight. */
    target: null,
    drafts(told) { drafts = told },
    /** The box of `whose`. */
    of(whose) {
      if (!all.has(whose)) all.set(whose, Object.assign(make(whose), { value: drafts[whose] ?? '' }))
      return all.get(whose)
    },
    /** Whether `whose`, whom Rig tells of, is in sight. If nobody is, it is from now on. */
    isOf(whose) { return whose !== null && (its.target ??= whose) === whose },
    /** Whether that is another one than before. */
    choose(whose) {
      if (whose === its.target) return false
      its.target = whose
      send({ t: 'show', target: whose })
      return true
    },
    typed(whose) { send({ t: 'draft', target: whose, text: its.of(whose).value }) },
    /** Sends what is in the box, if anything is. */
    enter(whose, more) {
      const box = its.of(whose)
      const text = box.value
      const attached = box.uploads?.map(file => file.id)
      if (attached?.length) {
        if (attached.some(id => !id)) return false
        more = { ...more, attached }
      } else if (!text.trim()) return false
      send({ t: 'prompt', target: whose, text, ...more })
      box.sentFiles?.()
      box.value = ''
      return true
    },
    all,
  }
  return its
}
