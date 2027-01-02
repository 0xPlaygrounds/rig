// The settings. `data` is { groups: [{ name, note, items }], group }, where `group` is the
// one to begin with, and an item has a title, a
// help sentence, its key, a kind (switch, choice, number, text, list), a default and, when the
// person changed it, a value. `act('set', item, value)`, `act('reset', item)`
// say what the person wants. With `reads` nothing can be changed, and it is the reason. To have another look, change this file or write your own.
import { control, element, finds, keyed, marked, text } from './list.js'

/** The settings: groups at the left, and a search through all of them by what they do. */
export function settings(root, data, act, leaves) {
  let group = data.group ?? data.groups[0]?.name
  const search = element('input', { type: 'search', placeholder: 'Search by what it does', value: data.search ?? '', aria: { 'aria-label': 'Search' } })
  const [side, list, foot] = [element('nav', { aria: { 'aria-label': 'Groups' } }), element('div', { className: 'rows', aria: { role: 'listbox' } }), element('footer')]
  let shown = []
  const draws = at => {
    const found = data.groups.map(one => [one, one.items.filter(it => finds(search.value, it.title, it.help, it.key, one.name))]).filter(([one, items]) => items.length && (search.value || one.name === group))
    shown = found.flatMap(([, items]) => items)
    side.replaceChildren(...data.groups.map(one => {
      const count = one.items.filter(it => finds(search.value, it.title, it.help, it.key, one.name)).length
      const changed = one.items.filter(it => it.value !== undefined || it.set).length
      return element('button', { type: 'button', className: count ? '' : 'none', aria: { 'aria-current': !search.value && one.name === group }, onclick: () => { group = one.name; search.value = ''; keys.at = 0; keys.draw() } }, one.name, text(!search.value && changed ? 'count changed' : 'count', String((search.value ? count : changed) || '')))
    }))
    let n = 0
    list.replaceChildren(...found.flatMap(([one, items]) => [search.value || one.note ? element('h3', {}, one.name, text('note', one.note ?? '')) : null, ...items.map(it => {
      const mine = n++
      const changed = it.value !== undefined || it.set
      return element('div', { className: `row ${changed ? 'changed' : ''} ${it.wrong ? 'wrong' : ''}`, aria: { role: 'option', 'aria-selected': mine === at }, onpointerdown: event => { if (keys.at !== mine && !event.target.closest('input, select, button')) { keys.at = mine; keys.draw() } } },
        element('div', { className: 'what' }, element('b', {}, ...marked(it.title, search.value)), element('p', {}, ...marked(it.help, search.value)),
          it.wrong ? element('p', { className: 'why', role: 'alert', textContent: it.wrong }) : null),
        element('div', { className: 'how' }, control(it, act),
          element('small', {}, changed && !it.reads ? element('button', { type: 'button', textContent: it.secret ? 'Remove' : `set back to ${it.defaultName ?? (it.kind === 'switch' ? it.default ? 'on' : 'off' : it.default?.length === 0 ? 'nothing' : it.default ?? 'nothing')}`, onclick: () => act('reset', it) }) : text('', 'as it comes'), ` · ${it.when === 'now' ? 'works now' : 'after a reload'}`)))
    })]).filter(Boolean))
    if (!shown.length) list.replaceChildren(element('p', { className: 'nothing', textContent: 'No setting does that.' }))
    const it = shown[Math.min(at, shown.length - 1)]
    foot.replaceChildren(text('', data.reads ? '↑↓ move · / search · ←→ group · Esc close' : '↑↓ move · Enter change · Backspace set back · / search · ←→ group · Esc close'), text('path', it ? `settings.toml  ${it.key}` : ''))
    return shown.length
  }
  function move(by) {
    if (search === document.activeElement) return false
    const index = data.groups.findIndex(it => it.name === group)
    side.children[index + by]?.click()
    return true
  }
  if (data.reads) for (const one of data.groups) for (const it of one.items) it.reads = true
  const keys = keyed(root, search, draws, data.reads ? { ArrowLeft() { return move(-1) }, ArrowRight() { return move(1) } } : {
    Enter(at) { const it = shown[at]; const field = list.querySelectorAll('.row')[at]?.querySelector('input, select, .switch'); if (it?.kind === 'switch') field.click(); else { field?.focus(); field?.select?.() } return true },
    ' '(at) { if (shown[at]?.kind !== 'switch') return false; act('set', shown[at], !(shown[at].value ?? shown[at].default)); return true },
    Backspace(at) { if (search === document.activeElement) return false; act('reset', shown[at]); return true },
    ArrowLeft() { return move(-1) },
    ArrowRight() { return move(1) },
  }, leaves)
  root.className = 'panel settings'
  root.tabIndex = -1
  const header = element('header', {}, element('b', { textContent: `Settings · ${data.machine}` }), search)
  const history = element('details', { className: 'history', open: data.expanded ?? false })
  if (data.history?.length && !data.reads) {
    header.append(element('button', { type: 'button', textContent: 'Undo', disabled: !data.undo, onclick: () => act('undo') }))
    history.append(element('summary', { textContent: `Recent changes · ${data.history.length}` }),
      ...data.history.slice().reverse().map(({ path, at, peer, page, undo }) => element('p', {},
        element('b', { textContent: `${undo ? 'Undid · ' : ''}${path.join('.')}` }),
        ` · ${new Date(at * 1000).toLocaleString()} · ${peer} · ${page}`)))
  }
  header.append(element('button', { type: 'button', textContent: 'Esc', title: 'Close', onclick: leaves }))
  root.replaceChildren(header, element('div', { className: 'body' }, side, list), foot)
  if (history.childElementCount) header.after(history)
  if (data.reads) header.after(element('p', { className: 'problem', role: 'status', textContent: data.reads }))
  keys.at = data.at ?? 0
  keys.draw()
  return { draw: keys.draw, search, reads: !!data.reads, place: () => ({ group, at: keys.at, search: search.value, expanded: history.open }) }
}
