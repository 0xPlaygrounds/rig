// The session owns the item IDs and the revision. Filtering never renumbers them.
import { element, finds, keyed, marked, text } from './list.js'

/** Show a plugin picker and answer with the chosen ids or the line that was typed. */
export function picker(root, data, choose, cancel, takes = true) {
  const { title, items, multiple, free_text: free, secret } = data
  const search = element('input', { type: secret ? 'password' : 'text', placeholder: free ? 'Enter a value' : 'Type to narrow', spellcheck: false, autocomplete: 'off', aria: { 'aria-label': title } })
  const list = element('div', { className: 'rows', aria: { role: 'listbox', 'aria-multiselectable': !!multiple } })
  const more = element('div', { className: 'more' })
  const checked = new Set(items.filter(i => i.checked).map(i => i.id))
  const parents = new Set(items.map(i => i.parent).filter(id => id != null))
  const open = new Set(data.open_all ? parents : [])
  const byId = new Map(items.map(i => [i.id, i]))
  for (let p = byId.get(data.selected)?.parent; p != null && !open.has(p); p = byId.get(p)?.parent) open.add(p)
  const typed = { label: 'Use what I typed' }
  let shown = []
  const take = it => {
    if (free && it === typed) {
      const value = search.value
      search.value = ''
      choose([], value)
    } else if (multiple) choose([...checked])
    else if (it) choose([it.id])
  }
  const toggle = it => {
    if (!it || it === typed) return false
    if (checked.has(it.id)) checked.delete(it.id)
    else checked.add(it.id)
    keys.draw()
    return true
  }
  const branch = (it, expand) => {
    if (!it || !parents.has(it.id)) return false
    if (expand) open.add(it.id)
    else open.delete(it.id)
    keys.draw()
    return true
  }
  const draws = at => {
    const query = secret ? '' : search.value
    const depth = new Map()
    shown = items.filter(it => {
      if (it.parent != null && !query && (!open.has(it.parent) || !depth.has(it.parent))) return false
      depth.set(it.id, (depth.get(it.parent) ?? -1) + 1)
      return finds(query, it.label, it.more ?? '', ...(it.detail ?? []).flat())
    })
    if (free) shown.push(typed)
    list.replaceChildren(...shown.map((it, n) => {
      const children = parents.has(it.id)
      const tick = multiple && it !== typed
      const row = element('div', { className: 'row', aria: { role: 'option', 'aria-selected': n === at }, onclick() {
        keys.at = n
        if (tick) toggle(it)
        else take(it)
      } },
      children ? element('button', { type: 'button', textContent: open.has(it.id) ? '▾' : '▸', aria: { 'aria-expanded': open.has(it.id) }, onclick(event) { event.stopPropagation(); keys.at = n; branch(it, !open.has(it.id)); search.focus() } }) : null,
      text('sign', tick ? checked.has(it.id) ? '✓' : '○' : it.id === data.selected ? '●' : ''),
      element('b', {}, ...marked(it.label, query)), element('span', { className: 'note' }, ...marked(it.detail?.map(pair => pair.join(' ')).join(' ') ?? '', query)))
      row.style.paddingLeft = `${1 + 2 * (depth.get(it.id) ?? 0)}ch`
      return row
    }))
    const it = shown[at]
    more.replaceChildren(...it ? [element('b', { textContent: it.label }), ...(it.detail ?? []).map(([name, value]) => element('div', { className: 'line' }, text('name', name), text('', value))), text('', it.more ?? '')] : ['No matches.'])
    return shown.length
  }
  const leave = () => { search.value = ''; cancel() }
  const keys = keyed(root, search, draws, {
    Enter(at) { take(shown[at]); return true },
    Tab(at) { return multiple && toggle(shown[at]) },
    ArrowRight(at) { return !search.value && branch(shown[at], true) },
    ArrowLeft(at) { return !search.value && branch(shown[at], false) },
  }, leave)
  root.classList.add('panel', 'picker')
  root.tabIndex = -1
  root.replaceChildren(element('div', { className: 'body' }, list, more),
    element('footer', {}, element('button', { type: 'button', textContent: 'Enter take', onclick: () => take(shown[keys.at]) }),
      text('', multiple ? 'Tab tick · ↑↓ move' : '↑↓ move'), element('button', { type: 'button', textContent: 'Esc leave', onclick: leave }), text('path', title)),
    element('label', {}, text('sign', '›'), text('command', title), search))
  if (data.body) root.prepend(element('p', { textContent: data.body }))
  keys.draw()
  keys.at = Math.max(0, shown.findIndex(it => it.id === data.selected))
  keys.draw()
  if (takes) search.focus()
}
