// What the lists of settings, plugins and commands share: making elements, marking what was
// searched for, a list that keys, mouse and finger move through, and a field for a value.

export const element = (tag, more = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), more)
  for (const [name, value] of Object.entries(more.aria ?? {})) node.setAttribute(name, value)
  node.append(...children.filter(it => it !== null && it !== undefined && it !== false))
  return node
}
export const text = (className, textContent) => element('span', { className, textContent })
/** `words` with what was searched for marked. */
export function marked(words, search) {
  const sought = search.toLowerCase().split(/\s+/).filter(Boolean)
  const parts = []
  let rest = words
  while (rest) {
    const at = Math.min(...sought.map(word => rest.toLowerCase().indexOf(word)).filter(at => at >= 0), Infinity)
    if (at === Infinity) { parts.push(rest); break }
    const word = sought.find(word => rest.toLowerCase().startsWith(word, at))
    parts.push(rest.slice(0, at), element('mark', { textContent: rest.slice(at, at + word.length) }))
    rest = rest.slice(at + word.length)
  }
  return parts
}
export const finds = (search, ...words) => { const all = words.join(' ').toLowerCase(); return search.toLowerCase().split(/\s+/).every(word => all.includes(word)) }

/** A list that keys, mouse and finger move through. `rows` gives its rows, each with what `keys` do. */
export function keyed(root, search, draws, keys, leaves) {
  let at = 0
  const its = {
    get at() { return at },
    set at(next) { at = next },
    draw() {
      const count = draws(at)
      const next = Math.min(Math.max(at, 0), Math.max(0, count - 1))
      if (next !== at) { at = next; draws(at) }
      root.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest' })
      return count
    },
    move(by) { at += by; its.draw() },
  }
  root.onkeydown = event => {
    if (event.isComposing) return
    const editing = event.target !== search && event.target.matches('input, select, textarea')
    const { key } = event
    const moves = { ArrowUp: -1, ArrowDown: 1, PageUp: -8, PageDown: 8 }[key]
    if (key === 'Escape') { if (editing) { its.draw(); root.focus() } else if (search?.value) { search.value = ''; at = 0; its.draw() } else leaves() }
    else if (editing) return
    else if (moves) its.move(moves)
    else if (key === '/' && search && event.target !== search) search.focus()
    else if (event.target === search && key.length === 1 && key !== ' ') return
    else if (!keys[key]?.(at)) return
    event.preventDefault()
  }
  if (search) search.oninput = () => { at = 0; its.draw() }
  return its
}

/** One setting's way to be changed, where its value is shown. */
export function control(one, act) {
  const now = one.value ?? one.default
  if (one.kind === 'switch') return element('button', { type: 'button', className: `switch ${now ? 'on' : ''}`, aria: { role: 'switch', 'aria-checked': !!now, 'aria-label': one.title }, onclick: () => act('set', one, !now) }, text('', now ? 'on' : 'off'))
  if (one.kind === 'choice') return element('select', { aria: { 'aria-label': one.title }, onchange() { act('set', one, this.value) } }, ...one.choices.map(([value, name]) => new Option(name ?? value, value, false, value === now)))
  const shown = Array.isArray(now) ? now.join(', ') : now ?? ''
  const field = element('input', { value: one.typed ?? shown, placeholder: one.none ?? '', inputMode: one.kind === 'number' ? 'numeric' : 'text', spellcheck: false, autocomplete: 'off', aria: { 'aria-label': one.title, 'aria-invalid': !!one.wrong } })
  field.onchange = () => act('set', one, field.value)
  return element('span', { className: `field ${one.kind}` }, field, one.unit ? text('unit', one.unit) : null)
}
