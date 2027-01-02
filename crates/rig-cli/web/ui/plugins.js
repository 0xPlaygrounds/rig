// Ticks are local until Apply. A build uses the revision returned by the batch, never a later read.
import { element, finds, keyed, marked, text } from './list.js'

export function plugins(root, { machine, call, current, close, problem, rest }) {
  const search = element('input', { type: 'search', placeholder: 'Search by what it does', aria: { 'aria-label': 'Search' } })
  const list = element('div', { className: 'rows', role: 'listbox' })
  const availability = text('availability', '')
  const state = element('div', { className: 'state', role: 'status', hidden: true })
  const foot = element('footer')
  const changes = new Map()
  let data, shown = [], saving = false, reading = false, version = 0
  let unavailable = false
  const busy = () => saving || !!data?.build && !data.build.failed
  const wants = item => changes.get(item.id) ?? item.wanted
  function draw(at) {
    if (!data) return 0
    const { plugins, build, blocked, packaged } = data
    availability.hidden = !blocked
    availability.textContent = blocked ? blocked + (packaged ? ' Included plugins can change at the next start.' : '') : ''
    shown = plugins.filter(it => finds(search.value, it.name, it.help, it.more, it.id, it.parent))
    state.hidden = !build
    if (build) state.replaceChildren(text('name', build.failed ? 'Build failed. Session continues.' : 'Building'),
      text('much', build.now), build.failed ? '' : element('button', { type: 'button', disabled: saving, textContent: 'Stop', onclick: () => apply(true) }))
    list.replaceChildren(...shown.map((it, n) => {
      const here = n === at
      const on = wants(it)
      const pending = changes.has(it.id)
      const status = !blocked ? it.state : it.unavailable ? 'Unavailable' : it.state?.replace('next reload', 'next start')
      const says = pending ? on ? 'will be on' : 'will be off' : status
      return element('div', { className: `row ${on ? 'on' : ''} ${pending ? 'waits' : ''}`, aria: { role: 'option', 'aria-selected': here },
        onclick() { keys.at = n; keys.draw() } },
        element('button', { type: 'button', className: 'box', disabled: busy() || !!it.unavailable, aria: { role: 'switch', 'aria-checked': on, 'aria-label': it.name }, textContent: on ? '[●]' : '[ ]', onclick(event) { event.stopPropagation(); toggle(n) } }),
        element('div', { className: 'what' }, element('b', {}, ...marked(it.name, search.value)), element('p', {}, ...marked(it.help, search.value)),
          here && !it.branch ? element('p', { className: 'details' }, ...marked(it.id, search.value),
            ` · ${it.on ? 'Running' : 'Not running'} · default ${it.default ? 'on' : 'off'}`) : null,
          here && it.needs?.length ? element('p', { className: 'needs' }, `Provided by ${it.needs.join(', ')}.`) : null,
          here && it.why ? element('pre', { className: 'why', textContent: 'Turning this off takes away ' + it.why + '.' }) : null),
        text('says', says))
    }))
    if (!shown.length) list.append(text('nothing', 'No plugin does that.'))
    const idle = blocked ? 'Save for next start' : build?.failed ? 'Try again' : 'Build and reload'
    const label = changes.size ? `${blocked ? 'Save' : 'Apply'} ${changes.size} change${changes.size === 1 ? '' : 's'}` : idle
    foot.replaceChildren(text('', '↑↓ move · Space on or off · a apply · / search · Esc close'),
      element('button', { type: 'button', className: changes.size ? 'apply pending' : 'apply', disabled: busy() || !!blocked && !changes.size, textContent: label, onclick: () => apply(false) }))
    return shown.length
  }
  function toggle(at) {
    const item = shown[at]
    if (!item || item.unavailable || busy()) return false
    if (changes.has(item.id)) changes.delete(item.id)
    else changes.set(item.id, !item.wanted)
    keys.at = at
    keys.draw()
    root.focus()
    return true
  }
  const keys = keyed(root, search, draw, {
    ' '(at) { return document.activeElement !== search && toggle(at) },
    Enter: toggle,
    a() { if (changes.size || data?.build?.failed) apply(false); return true },
  }, close)
  root.className = 'panel plugins'
  root.tabIndex = -1
  root.replaceChildren(element('header', {}, element('b', { textContent: `Plugins · ${machine}` }), search,
    element('button', { type: 'button', textContent: 'Esc', onclick: close })), availability, state, list, foot)
  root.focus()
  function update(result) {
    if (changes.size && data.revision !== result.revision) {
      changes.clear()
      problem('Plugin settings changed elsewhere. Check the new list and select your changes again.')
    }
    data = result
    keys.draw()
  }
  async function read() {
    if (unavailable || reading || saving || !current() || document.hidden) return
    const asked = version
    reading = true
    try {
      const result = await call({ op: 'plugins' })
      if (!current() || asked !== version) return
      if (!data || result.revision !== data.revision || result.blocked !== data.blocked || result.build || data.build ||
        data.plugins.some((item, i) => item.on !== result.plugins[i]?.on)) update(result)
    } catch (error) {
      if (!current() || asked !== version) return
      unavailable = !data && ['invalid', 'refused'].includes(error.why)
      problem(error.text)
    } finally { reading = false }
  }
  async function apply(stop) {
    if (!current() || !data || saving || !stop && busy()) return
    version++
    saving = true
    root.querySelector('.problem')?.remove()
    keys.draw()
    try {
      if (stop) {
        await call({ op: 'run', line: '/reload cancel' })
        if (!current()) return
        const result = await call({ op: 'plugins' })
        if (current()) data = result
      } else {
        if (changes.size) {
          const result = await call({ op: 'turn', revision: data.revision, changes: Array.from(changes, ([id, on]) => ({ id, on })) })
          if (!current()) return
          changes.clear()
          data = result
        }
        if (data.blocked) return
        const result = await call({ op: 'build', revision: data.revision })
        if (current()) data = result
      }
    } catch (error) {
      if (current()) problem(error.text)
    } finally {
      saving = false
      if (current()) { keys.draw(); rest(root) }
    }
  }
  return read
}
