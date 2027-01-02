// What is in sight, and who has the keys, changes only by something that the person does. What
// finishes later may offer itself, and never moves them. The one exception is what they asked for
// and are plainly waiting for, as they touched nothing since.
let touched = 0
for (const kind of ['keydown', 'pointerdown', 'wheel', 'beforeinput', 'drop']) addEventListener(kind, event => { if (!event.repeat) touched++ }, { capture: true, passive: true })

/** Called as the person asks for something. Gives a function that says whether they still wait for it. */
export function asked() {
  const at = touched
  return () => at === touched
}
