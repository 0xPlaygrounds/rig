// What is in sight, and who has the keys, changes only by something that the person does. What
// finishes later may offer itself, and never moves them. The one exception is what they asked for
// and are plainly waiting for, as they touched nothing since.
let [touched, last, composing] = [0, null, false]
const held = new Set()
const on = (kind, does) => addEventListener(kind, does, { capture: true, passive: true })
for (const kind of ['keydown', 'pointerdown', 'wheel', 'beforeinput', 'drop', 'compositionstart', 'compositionend']) on(kind, () => { touched++ })
on('keydown', ({ key, code, metaKey }) => {
  // With Meta down macOS never says that another key is up again.
  if (!metaKey && !['Control', 'Shift', 'Alt', 'AltGraph', 'Meta'].includes(key)) held.add(last = code)
})
on('keyup', ({ code }) => held.delete(code))
on('compositionstart', () => { composing = true })
on('compositionend', () => { composing = false })
// Who comes back to the window looks anew. Keys that go up elsewhere are not heard here.
on('focus', ({ target }) => { if (target === window) touched++ })
on('blur', ({ target }) => { if (target === window) held.clear() })

/** Called as the person asks for something. Gives a function that says whether they still wait for it. The key that asked may still be down. */
export function asked() {
  const [at, by] = [touched, last]
  return () => at === touched && !composing && [...held].every(code => code === by)
}

/** Whether an offer to show the agent `target` still stands: it is there, and not in `sight`. */
export const stands = (page, target, sight = page.target) => target !== sight && page.agents.some(agent => agent.group && agent.target === target)
