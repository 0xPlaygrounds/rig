// A form belongs to the owner that described it, even if the selection changes while it is open.
import { element } from './list.js'
import { plugins } from './plugins.js'
import { settings } from './settings.js'

const title = path => path.join(' · ').replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())

function field(item) {
  const key = item.path.join('.')
  const shown = { ...item, key, title: title(item.path.slice(1)), help: item.description, when: item.apply }
  if (item.secret) { delete shown.value; shown.default = null; shown.kind = 'text' }
  return shown
}

function parse(item, value) {
  if (item.kind === 'number') {
    const n = Number(value)
    if (!value.trim() || !Number.isFinite(n) || Number.isInteger(n) && !Number.isSafeInteger(n)) throw { text: 'Enter a number in range.' }
    return n
  }
  if (item.kind === 'list') {
    let list
    try { list = JSON.parse(value) } catch { /* diagnosed below */ }
    if (!Array.isArray(list) || list.some(s => typeof s !== 'string')) throw { text: 'Enter a list of strings, like ["first", "second"].' }
    return list
  }
  return value
}

export function panels(page) {
  let active
  function open(name) {
    active?.close()
    if (page.tooOld(name === 'plugins' ? 16384 : 1)) return
    const target = page.target
    if (name === 'plugins' && !target) return page.notice('Choose a running agent to change plugins.')
    let timer
    const machine = page.agent?.node ?? 'this machine'
    const root = element('dialog', { textContent: `Reading ${name}…` })
    document.body.append(root)
    root.showModal()
    const close = () => {
      clearInterval(timer)
      root.close()
      root.remove()
      active = null
      page.toLine()
    }
    const view = active = { close, target }
    root.oncancel = event => { event.preventDefault(); close() }
    let revision, form, saving = false, reading = false
    const current = () => active === view && target === page.target
    const call = request => page.call(target, request)
    function problem(text) {
      root.querySelector('.problem')?.remove()
      root.prepend(element('p', { className: 'problem', role: 'alert', textContent: text }))
    }
    function show(result, issue) {
      revision = result.revision
      const groups = result.sections.map(section => ({ name: section.name, note: section.description, items: section.fields.map(field) }))
      const place = form?.place()
      if (issue) {
        const item = groups.flatMap(g => g.items).find(i => i.key === issue.key)
        if (item) Object.assign(item, issue)
      }
      // Rig says whether this session can change them; nobody finds out by trying.
      const reads = result.changes === true ? '' : 'This session runs an older Rig. You can read its settings here; changing them needs a newer session.'
      form = settings(root, { groups, machine, reads, history: result.history, undo: result.undo, ...place }, act, close)
      page.rest(root)
    }
    async function read() {
      if (!current() || saving || reading || document.hidden || root.querySelector('.field:focus-within,.field button:not([hidden]),.wrong')) return
      reading = true
      const before = revision
      try {
        const result = await call({ op: 'settings', revision })
        if (!current() || saving || revision !== before || root.querySelector('.field:focus-within,.field button:not([hidden])')) return
        if (result.sections) show(result)
      } catch (error) {
        if (current() && form) problem(error.text)
        else if (current()) {
          // There is nothing to see, so what is there is the way out. It is not asked again.
          clearInterval(timer)
          root.replaceChildren(element('p', { textContent: error.text }), element('button', { type: 'button', textContent: 'Close', onclick: close }))
        }
      } finally { reading = false }
    }
    async function act(op, item, value) {
      if (form?.reads || (!item && op !== 'undo') || saving || !current()) return
      saving = true
      const request = { ...{ set: { op: 'set' }, reset: { op: 'reset' }, undo: { op: 'undo' } }[op], revision, path: item?.path }
      try {
        if (op === 'set') request.value = parse(item, value)
        const result = await call(request)
        if (current()) show(result)
      } catch (error) {
        if (!current()) return
        if (op === 'undo') { problem(error.text); return }
        const issue = { key: item.key, wrong: item.secret ? 'The secret could not be saved. Check its value and try again.' : error.text, typed: item.secret ? undefined : value }
        if (error.why === 'conflict') {
          try {
            const fresh = await call({ op: 'settings' })
            if (current()) show(fresh, issue)
          } catch (why) { if (current()) problem(why.text) }
        } else {
          Object.assign(item, issue)
          form.draw()
          page.rest(root)
        }
      } finally { saving = false }
    }
    const refresh = name === 'plugins' ? plugins(root, { machine, call, current, close, problem, rest: page.rest }) : read
    timer = setInterval(refresh, 1500)
    refresh()
  }
  return {
    commands: ['settings', 'plugins'].map(name => ({ name, group: 'Rig', does: () => open(name) })),
    mark() { if (active && active.target !== page.target) active.close() },
  }
}
