// The line to write in, with the keys of the terminal: files after @, commands after /, what was written
// before in this project, and the person's own keys from settings.toml. What the session knows of these is asked of it.

import { asked } from './asked.js'

/** What is before the caret, from the @ on, if a file is being named there. */
export const names = text => /(?:^|\s)@(?:"[^"]*|[^\s"]*)$/.test(text)

/** Whether `event` is the key that settings.toml calls `name`, such as `f6` or `alt+shift+n`. */
export function isKey(event, name) {
  const parts = name.toLowerCase().split('+')
  const key = parts.pop() || '+'
  const held = { ctrl: event.ctrlKey, alt: event.altKey, shift: event.shiftKey, super: event.metaKey }
  const named = { esc: 'escape', space: ' ', pageup: 'pageup', pagedown: 'pagedown', up: 'arrowup', down: 'arrowdown', left: 'arrowleft', right: 'arrowright' }[key] ?? key
  // A sign is typed with Shift on some keyboards and without on others.
  const shifted = key.length > 1 || /[a-z0-9]/.test(key)
  return event.key.toLowerCase() === named && Object.entries(held).every(([mod, is]) => mod === 'shift' && !shifted || is === parts.includes(mod))
}

/** The keys of the terminal, where settings.toml has no others. Ctrl+B is the window's own. */
const USUAL = { next: 'f7', prev: 'f6', sub_next: 'shift+f7', sub_prev: 'shift+f6', attention: 'f8', last: 'shift+f8', close: 'f9' }

/** Goes through `all`, the newest last, from `at` steps back; 0 is what the person had written. */
export const back = (all, at, by) => Math.max(0, Math.min(all.length, at + by))

/** Right after the window opened Rig does not know its agents yet, and says of each that it is gone. */
export async function patient(page, request, whose) {
  for (let again = 10; ; again--) {
    try { return await (page.call ?? rig.call)(whose, request) } catch (error) {
      if (error?.why !== 'gone' || !again || page.target !== whose) throw error
      await new Promise(resolve => setTimeout(resolve, 250))
    }
  }
}

/** What is typed for a command, without a / before it. */
const word = ({ name }) => name.replace(/^\//, '')
/** The command whose whole name is in `text`, with nothing after it that it does not take. */
export const called = (all, text) => all.find(one => text.trimEnd() === `/${word(one)}` || one.args && text.startsWith(`/${word(one)}`) && /\s/.test(text[word(one).length + 1]))
/** Why `text` is no command though it looks like one, as the terminal says it. A name with a second / is a path. */
export function refusal(all, text) {
  const [, name, rest] = /^(\/[^\s/]+)(?:\s+([^]*))?$/.exec(text.trimEnd()) ?? []
  if (!name) return null
  return all.some(one => `/${word(one)}` === name) ? `${name} takes no text after it: “${rest}”.` : `Unknown command ${name}.`
}
/** The commands that `text` may become: those that begin so, that have it in their name, and that are told of with it. */
export function offered(all, text) {
  if (!/^\/[^\n]*$/.test(text)) return []
  const its = called(all, text)
  if (its?.args && text.includes(' ')) return [its]
  const sought = text.slice(1).toLowerCase()
  const rank = one => one === its ? 0 : word(one).toLowerCase().startsWith(sought) ? 1 : word(one).toLowerCase().includes(sought) ? 2 : one.help?.toLowerCase().includes(sought) ? 3 : 4
  return sought.includes('/') ? [] : all.filter(one => rank(one) < 4).sort((a, b) => rank(a) - rank(b))
}

export const line = page => {
  const ask = (request, whose = page.target) => patient(page, request, whose)

  // --- the list over the line: files after @, commands after /. It only looks at what is written.
  const list = Object.assign(document.createElement('div'), { id: 'paths' })
  list.setAttribute('role', 'listbox')
  let [items, chosen, shut, query, start] = [[], 0, null, 0, 0]
  /** Whether the person went to the chosen one, and whether they sent the commands away. */
  let [picked, hushed] = [false, false]
  function close() { query++; items = []; picked = false; shut?.(); shut = null }
  function choose(now) {
    chosen = now
    for (const [i, node] of [...list.children].entries()) node.setAttribute('aria-selected', i === chosen)
    list.children[chosen]?.scrollIntoView({ block: 'nearest' })
  }
  function take(one) {
    const text = one.folder ? one.text.replace(/"$/, '') : `${one.text} `
    const at = start
    close()
    page.write(text, at, page.line.selectionStart)
  }
  function show(all, name, row, takes) {
    items = all
    picked = false
    list.setAttribute('aria-label', name)
    list.replaceChildren(...all.map(one => {
      const node = row(one)
      node.setAttribute('role', 'option')
      // The line keeps the keys. A finger that scrolls the list is no click.
      node.onmousedown = event => event.preventDefault()
      node.onclick = () => takes(one)
      return node
    }))
    if (!shut) { const over = page.over(list); shut = () => { const box = document.activeElement; over(); if (box !== document.body) box?.focus() } }
  }
  function run(one) {
    const why = one.why?.()
    if (why) return page.notice(why)
    const text = page.line.value
    page.write('', 0, text.length)
    if (one.args) one.does(text.trim())
    else one.does()
  }
  const complete = one => page.write(`/${word(one)}${one.args ? ' ' : ''}`, 0, page.line.value.length)
  const pick = one => one.args && called([one], page.line.value) !== one ? complete(one) : run(one)
  function slash(pasted) {
    const text = page.line.value
    if (!text.startsWith('/')) hushed = false
    const all = hushed || pasted ? [] : offered(page.commands(), text)
    if (!all.length) return close()
    show(all, 'Commands that match', one => {
      const node = page.row('', `/${word(one)}`)
      const more = one.help ?? (one.key && `Ctrl+B ${one.key}`)
      if (more) node.append(Object.assign(document.createElement('span'), { textContent: more.split('\n')[0] }))
      return node
    }, pick)
    // Only what begins so is meant by Enter. The others have to be gone to.
    choose(word(all[0]).toLowerCase().startsWith(text.slice(1).toLowerCase()) || called(all, text) ? 0 : -1)
  }
  async function look(event) {
    const { line: box, target } = page
    if (event?.target === box) select(null)
    const mine = ++query
    const before = box?.value.slice(0, box.selectionStart) ?? ''
    if (!box || box.selectionStart !== box.selectionEnd) return close()
    if (!names(before)) {
      slash(event?.inputType === 'insertFromPaste')
      const text = box.value
      if (text.startsWith('/')) page.commandsCome()?.then(() => { if (!picked && page.line === box && box.value === text) slash(event?.inputType === 'insertFromPaste') }, () => {})
      return
    }
    // No name of a file is longer, and the whole of a long message is nobody's business here.
    const from = Math.max(0, before.length - 1000)
    let told
    try { told = await ask({ op: 'complete', text: before.slice(from) }, target) } catch (error) { console.warn(`no files: ${error?.text ?? error?.message ?? error} (${error?.why ?? ""})`); told = { items: [] } }
    if (mine !== query || page.target !== target) return
    const found = told.items ?? []
    start = from + (told.start ?? 0)
    if (told.more) setTimeout(() => { if (mine === query) look() }, 150)
    if (!found.length) { items = []; if (!told.more) close(); return }
    show(found, 'Files', one => page.row('', one.path), take)
    choose(0)
  }
  page.$('composer').addEventListener('input', look)
  page.$('composer').addEventListener('focusout', () => setTimeout(() => { if (items.length && document.activeElement !== page.line) close() }))

  // --- what was written before, and the keys
  /** By agent, as those of another machine have another project: what was told, and when it was asked. */
  const known = new Map()
  /** The keys that were told last. They are the same person's until the next agent's are known. */
  let keys = {}
  const before = () => known.get(page.target)?.before ?? []
  /** By agent, the drafts that were thrown away in this window, each with the row it came after. */
  const thrown = new Map()
  function keep(draft, whose) {
    const text = draft.trim()
    if (!text) return
    thrown.set(whose, [...thrown.get(whose) ?? [], { text, after: whose === page.target ? page.rows.at(-1)?.id : null }])
    // A session of an older build has no place for it. In this window it is there all the same.
    ask({ op: 'keep', text }, whose).catch(() => {})
  }
  /** Asks what this agent's session knows, unless that was done a moment ago. */
  function learn() {
    const { target } = page
    const its = known.get(target)
    if (target === null || its && Date.now() - its.asked < 30_000) return its?.comes
    const now = { before: its?.before, keys: its?.keys, rewind: its?.rewind, asked: Date.now() }
    known.set(target, now)
    now.comes = ask({ op: 'writing' }, target).then(
      told => {
        now.rewind = told.rewind
        now.before = told.before ?? []
        now.keys = told.keys ?? {}
        if (page.target === target) keys = now.keys
      },
      // A session of an older build. What was said in this conversation is there all the same.
      () => { now.before ??= [] })
    if (now.keys) keys = now.keys
    return now.comes
  }
  /** Where the person is in it, with which agent, and what they had written. */
  let walk = null
  const written = () => {
    const { rows } = page
    const own = thrown.get(page.target) ?? []
    const after = id => own.filter(one => one.after === id).map(({ text }) => text)
    const here = rows.flatMap(({ id, kind, by, text }) => [...kind === 'user' && !by ? [text] : [], ...after(id)])
    const loose = own.filter(one => rows.every(({ id }) => id !== one.after)).map(({ text }) => text)
    const all = [...before(), ...loose, ...here]
    return all.filter((text, i) => all.lastIndexOf(text) === i)
  }
  /** One who changes a text that came back goes on with that. What they had written before is kept. */
  function leaves() {
    if (walk?.at) keep(walk.own, walk.whose)
    walk = null
  }
  function go(by) {
    const box = page.line
    const { target } = page
    // One who is quicker than the answer gets it as it comes, unless they wrote something meanwhile.
    if (!known.get(target)?.before) {
      const text = box.value
      Promise.resolve(learn()).then(() => { if (page.target === target && page.line.value === text) go(by) })
      return
    }
    if (walk?.shows !== box.value) { leaves(); walk = { whose: target, all: written(), at: 0, own: box.value, shows: box.value } }
    const { all } = walk
    const at = back(all, walk.at, by)
    if (at === walk.at) return
    const text = at ? all[all.length - at] : walk.own
    Object.assign(walk, { at, shows: text })
    page.write(text, 0, box.value.length)
    close()
  }
  /** Puts `text` in the history of `whose` project, who need not be in sight any more as it is thrown away. */
  page.keep = keep
  /** Empties the line. What was in it can be had back with Up. */
  function empty() {
    const text = page.line.value
    if (walk?.shows !== text) { leaves(); keep(text, page.target) } else leaves()
    page.write('', 0, text.length)
  }
  /** What was said to be no command. Sent once more as it is, it is a message. */
  let refused = null
  page.$('composer').addEventListener('input', () => {
    const { line: box } = page
    if (box?.value !== refused) refused = null
    if (walk && box?.value !== walk.shows) leaves()
  })
  // Alt+Up reads the transcript. Plain Up still walks what the person typed.
  let selected
  function select(item) {
    selected?.nodes.forEach(node => node.removeAttribute('aria-current'))
    selected = item
    if (!item) return
    for (const node of item.nodes) node.setAttribute('aria-current', 'true')
    item.nodes[0].scrollIntoView({ block: 'nearest' })
  }
  function step(up) {
    const chat = page.$('log').querySelector('.chat:not([hidden])')
    if (!chat) return
    // A message can span reasoning, text and attachments. A call also has a mark of its own.
    const marks = [], messages = new Map()
    for (const node of chat.children) {
      const id = node.dataset.id
      const message = /^(m[0-9]+)[./][0-9]+$/.exec(id)?.[1]
      if (message) {
        if (!messages.has(message)) {
          const item = { id: message, message, nodes: [] }
          messages.set(message, item)
          marks.push(item)
        }
        messages.get(message).nodes.push(node)
      }
      if (!message || id.includes('/')) marks.push({ id, nodes: [node] })
    }
    const at = marks.findIndex(item => item.id === selected?.id)
    if (at < 0 && !up) return
    if (up && at === 0) return page.$('older').click()
    select(at < 0 ? marks.at(-1) : marks[at + (up ? -1 : 1)])
  }
  async function rewind() {
    const { target } = page
    const { message } = selected
    if (!message) return page.notice('Select a message with Alt+Up, then press Enter to branch.')
    select(null)
    const still = asked()
    try {
      const { show, draft } = await page.call(target, { op: 'rewind', message })
      page.comes(still, show, page.$('composer'), () => { if (draft) page.put(show, draft) })
    } catch (error) { if (page.target === target) page.notice(error.text) }
  }
  // --- words that no model got yet
  const waits = () => page.rows.some(({ kind }) => kind === 'waiting')
  /** Takes them back, before what is in the line. One of them if `newest`. */
  async function takeBack(newest) {
    const { target } = page
    const { texts = [] } = await ask({ op: 'unsent', newest }, target).catch(() => ({}))
    if (!texts.length) return
    page.put(target, texts.join('\n\n'))
  }
  /** Whether the caret is in the first line of what is written, or for -1 in the last. */
  const edge = (box, by) => box.selectionStart === box.selectionEnd && !(by > 0 ? box.value.slice(0, box.selectionStart) : box.value.slice(box.selectionEnd)).includes('\n')

  let last = null
  /** Tells where the caret is in each line that is not empty, when it moved without a key that writes. */
  let caret = ''
  function leave() {
    const { line: box, target } = page
    const now = box?.value ? `${target} ${box.selectionStart}` : ''
    if (now && now !== caret) page.send({ t: 'draft', target, text: box.value, at: box.selectionStart })
    caret = now
  }
  page.$('composer').addEventListener('focusout', leave)
  page.$('composer').addEventListener('keyup', event => { if (/^(Arrow|Home|End)/.test(event.key)) leave() })
  const bound = (event, name) => (keys[name] ?? USUAL[name]) && isKey(event, keys[name] ?? USUAL[name])
  const moves = { next: ']', prev: '[', attention: 'a', last: 'Backspace' }
  page.closes = event => bound(event, 'close')

  return {
    hear: { chat: learn },
    mark() {
      // Where the caret is matters when the person comes back.
      if (page.target !== last) { leave(); leaves(); select(null); last = page.target; refused = null; close(); keys = known.get(page.target)?.keys ?? keys }
      learn()
    },
    /** A command is run when its whole name is there. What only looks like one is said by a second Enter, and all else as it is written. */
    takes(box) {
      const text = box.value
      if (text.trim()) select(null)
      const { target } = page
      close()
      hushed = false
      if (!text.startsWith('/') || box.uploads?.length && text.trimEnd() !== '/quit') return false
      const one = called(page.commands(), text)
      if (one) { run(one); return true }
      const why = refusal(page.commands(), text)
      if (!why || refused === text) return false
      const comes = page.commandsCome()
      if (!comes) {
        refused = text
        page.notice(`${page.older.has(target) ? 'This session runs an older Rig, which takes no commands here.' : why} Enter sends it to the model as it is.`)
        return true
      }
      // One who is quicker than the list of commands waits for it, as /quit is not for the model.
      comes.then(() => { if (page.target === target && box.value === text) page.submit() }, error => page.notice(`Not sent, as the commands of this session are not known: ${error.text}`))
      return true
    },
    key(event, box) {
      if (event.isComposing) return false
      const { key, ctrlKey: ctrl, altKey: alt, metaKey: meta, shiftKey: shift } = event
      const plain = !ctrl && !alt && !meta && !shift
      const done = does => { event.preventDefault(); does(); return true }
      if (bound(event, 'sub_next')) return done(() => page.kin?.(1))
      if (bound(event, 'sub_prev')) return done(() => page.kin?.(-1))
      if (bound(event, 'prefix')) return done(page.menu)
      const named = Object.keys(moves).find(name => bound(event, name))
      if (named) return done(() => page.command(moves[named]))
      if (alt && !ctrl && !meta && !shift && (key === 'ArrowUp' || key === 'ArrowDown')) return done(() => step(key === 'ArrowUp'))
      if (selected?.nodes.some(node => node.isConnected) && plain) {
        if (key === 'Escape') return done(() => select(null))
        if (key === 'Enter') {
          const enabled = known.get(page.target)?.rewind
          if (enabled === undefined) return done(() => page.notice('Rewind is not known for this session. Press Esc to return to the input.'))
          if (enabled) return done(rewind)
        }
      }
      const only = ctrl && !alt && !meta && !shift ? key.toLowerCase() : ''
      const way = plain && key === 'ArrowUp' || only === 'p' ? 1 : plain && key === 'ArrowDown' || only === 'n' ? -1 : 0
      if (items.length) {
        const files = 'path' in items[0]
        if (way) return done(() => { picked = true; choose(chosen < 0 && way > 0 ? items.length - 1 : (chosen - way + items.length) % items.length) })
        if (plain && (key === 'Enter' || key === 'Tab') && files) return done(() => take(items[chosen]))
        if (plain && key === 'Tab') return done(() => complete(items[Math.max(0, chosen)]))
        if (plain && key === 'Enter' && picked) return done(() => pick(items[chosen]))
        if (plain && key === 'Enter' && chosen === 0 && !called(items, box.value)) return done(() => complete(items[0]))
        if (plain && key === 'Escape') return done(() => { hushed = !files; close() })
      }
      if (plain && key === 'Escape' && page.agent?.turn && waits()) {
        const { target, agent: { turn } } = page
        // The turn is stopped once they are back, or soon all the same. However late they come, they are not lost.
        const soon = new Promise(resolve => setTimeout(resolve, 800))
        return done(() => Promise.race([takeBack(false), soon]).finally(() => page.send({ t: 'stop', target, turn })))
      }
      if (way === 1 && box.value === '' && waits()) return done(() => takeBack(true))
      if (only === 'j') return done(() => page.write('\n'))
      // With something selected it copies, as anywhere in a browser.
      if (only === 'c' && box.value && box.selectionStart === box.selectionEnd && getSelection().isCollapsed) return done(empty)
      if (way && (walk?.shows === box.value || edge(box, way) && (only || box.value === ''))) return done(() => go(way))
      return false
    },
  }
}
