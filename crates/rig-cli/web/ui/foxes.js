// The foxes: nine of them, to keep the ones one loves and have their kits. It is the
// bake-off in which the person bred Ink, in the page's look.
import { INK, breed, fox, genesOf, codeOf, traits } from './ink.js'

const element = (tag, more, ...children) => { const node = Object.assign(document.createElement(tag), more); node.append(...children); return node }
const button = (textContent, onclick, more) => element('button', { type: 'button', textContent, onclick, ...more })

/** Fills `root`. `choose` gets the genes of the one that the person takes, and `shows` hears whether it is open. */
export function foxes(root, tones, choose, shows) {
  const random = Math.random
  /** What was before each step: { kin, kept }. */
  let line = []
  const now = () => line.at(-1)
  const begin = g => { const first = { g, name: g === INK ? 'Ink' : 'This one', from: [] }; return { kin: [first, ...breed([first], 8, .75, random)], kept: new Set() } }
  const title = element('h2')
  const arena = element('div', { className: 'arena' })
  const note = element('small', { role: 'status' })
  const wild = element('input', { type: 'range', min: 0, max: 100, value: 35, ariaLabel: 'How wild the kits are' })
  const next = button('Breed the next nine', () => {
    const { kin, kept } = now()
    const parents = kept.size ? [...kept].map(at => kin[at]) : [{ g: INK, name: 'Ink', from: [] }]
    const stay = kept.size ? parents.slice(0, 3).map(one => ({ ...one, stays: true })) : []
    line.push({ kin: [...stay, ...breed(parents, 9 - stay.length, kept.size ? wild.value / 100 : .95, random)], kept: new Set() })
    show()
  })
  const back = button('Back', () => { line.pop(); show() })
  const over = button('Start over', () => { line = [begin(INK)]; show() })
  const win = button('Give her to this session', () => { const { kin, kept } = now(); choose(kin[[...kept][0]].g); close() }, { className: 'win' })
  const shut = button('Close', () => close())
  root.append(element('header', {}, title, shut), arena, element('footer', {}, next, back, element('label', {}, 'Calm', wild, 'Wild'), over, win, note))
  function mark() {
    const { kin, kept } = now()
    title.textContent = `Foxes, generation ${line.length}`
    for (const [at, card] of [...arena.children].entries()) { card.classList.toggle('kept', kept.has(at)); card.querySelector('button').textContent = kept.has(at) ? 'Kept' : 'Keep'; card.querySelector('button').ariaPressed = kept.has(at) }
    back.disabled = line.length < 2
    win.disabled = kept.size !== 1
    next.textContent = kept.size ? 'Breed the next nine' : 'Show me nine others'
    const names = [...kept].map(at => kin[at].name)
    note.textContent = names.length > 1 ? `${names.join(', ')} will have kits.` : names.length ? `${names[0]} stays, and her kits vary on her.` : 'Keep one or more.'
  }
  function show() {
    arena.replaceChildren(...now().kin.map((one, at) => {
      const canvas = element('canvas')
      const its = fox(canvas, one.g, tones, { touch: true })
      const keep = button('Keep', () => { const { kept } = now(); if (!kept.delete(at)) { kept.add(at); its.love() } mark() })
      canvas.addEventListener('pointermove', event => its.sees(event.clientX, event.clientY), { passive: true })
      return element('article', {}, canvas, element('div', {}, element('b', { textContent: one.name }), element('small', { textContent: `${one.stays ? 'stayed' : one.from.length ? `kit of ${one.from.join(' and ')}` : one.g === INK ? 'the original' : 'the fox of this session'}. ${traits(one.g)}` })), keep)
    }))
    mark()
  }
  function close() { root.hidden = true; shows(false) }
  root.addEventListener('keydown', event => { if (event.key === 'Escape') close() })
  return { open(g) { if (!line.length || line.length === 1 && !now().kept.size) line = [begin(g)]; show(); root.hidden = false; shows(true); next.focus() }, codeOf, genesOf }
}
