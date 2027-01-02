// Goes before the scripts of each version of the page. It is the page's one way
// out, here the port that its tab gives it, and it answers the tab's questions
// about what can be seen. The page's policy lets it connect to nothing at all.
(() => {
  // The policy lets a page connect to nothing, but does not cover this everywhere.
  for (const name of Object.getOwnPropertyNames(window).filter(name => /RTC/.test(name))) Object.defineProperty(window, name, { value: undefined, writable: false, configurable: false })
  let port = null
  const early = []
  let hear = null
  /** More than this in a second is no person and no work of a page. It is counted here, as a tab that gets it all falls behind and never sees how much it is. */
  const FLOOD = 500
  let [since, said] = [0, 0]
  const post = message => {
    if (said > FLOOD) return
    if (performance.now() - since > 1000) [since, said] = [performance.now(), 0]
    if (++said > FLOOD) message = { flood: true }
    if (port) port.postMessage(message); else early.push(message)
  }

  /** When the commands were asked for. Until they have the keys, which takes a moment, what is pressed is for them too. */
  let handing = -1e9
  addEventListener('blur', () => { handing = -1e9 })
  addEventListener('keydown', event => {
    if (!event.isTrusted || event.timeStamp - handing > 700 || ['Control', 'Shift', 'Alt', 'Meta'].includes(event.key)) return
    event.preventDefault()
    event.stopImmediatePropagation()
    post({ then: event.key })
  }, true)
  // These keys are Rig's, and no page gets them. One that a script made up is none.
  addEventListener('keydown', event => {
    const key = event.key === '=' ? '+' : event.key
    if (!event.isTrusted || event.isComposing || event.altKey || event.metaKey || !(event.ctrlKey ? /^[b0-9+-]$/ : /^F9$/).test(key)) return
    event.preventDefault()
    event.stopImmediatePropagation()
    if (key === 'b') handing = event.timeStamp
    post({ command: key })
  }, true)

  // A click into the page says that the person wants to write here, also beside an open form.
  addEventListener('pointerdown', event => { if (event.isTrusted) post({ touched: true }) }, true)

  /** Where `word` is laid out, and where it can be read now. */
  function count(word) {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    const nodes = []
    let all = ''
    while (walker.nextNode()) {
      const node = walker.currentNode
      if (nodes.length && nodes.at(-1).node.parentNode !== node.parentNode) all += '\n'
      nodes.push({ node, from: all.length })
      all += node.data
    }
    const place = at => { const { node, from } = nodes.findLast(({ from }) => from <= at); return [node, at - from] }
    let [there, seen] = [0, 0]
    for (let at = all.indexOf(word); at >= 0; at = all.indexOf(word, at + word.length)) {
      const range = document.createRange()
      range.setStart(...place(at))
      const [last, offset] = place(at + word.length - 1)
      range.setEnd(last, offset + 1)
      const box = [...range.getClientRects()].find(({ width, height }) => width && height)
      if (!box) continue
      there++
      const owner = range.startContainer.parentElement
      const top = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2)
      let opacity = 1
      for (let node = owner; node; node = node.parentElement) opacity *= Number(getComputedStyle(node).opacity)
      if (top && owner.contains(top) && opacity > .2) seen++
    }
    return { there, seen }
  }

  /** The middle of the smallest control labelled with all of `words`. */
  function control(words) {
    const found = [...document.querySelectorAll('button, a, summary, [role=button], [role=tab], [role=option], [role=menuitem]')]
      .map(node => ({ node, box: node.getBoundingClientRect(), label: `${node.innerText} ${node.ariaLabel ?? ''} ${node.title}` }))
      .filter(({ node, box, label }) => box.width && box.height && !node.disabled && words.every(word => label.includes(word)))
      // Two that look the same can differ by a part of a pixel. Then it is the first.
      .sort((a, b) => Math.round(a.box.width) * Math.round(a.box.height) - Math.round(b.box.width) * Math.round(b.box.height))[0]
    return found && [found.box.x + found.box.width / 2, found.box.y + found.box.height / 2]
  }

  /** The first text box a person could see, and what it holds. */
  function textBox() {
    for (const node of document.querySelectorAll('textarea, input:not([type]), input[type=text], [contenteditable]')) {
      const { x, y, width, height } = node.getBoundingClientRect()
      if (!node.disabled && width > 20 && height > 5) return { at: [x + width / 2, y + height / 2], text: node.value ?? node.innerText }
    }
    return null
  }

  // On trial nobody can press a real key, so they are made up. One on trial must
  // not take the keys from the one in which the person types.
  const trial = location.search === '?trial'
  let focused = null
  if (trial) HTMLElement.prototype.focus = function () { focused = this }
  const box = () => focused ?? document.body
  const press = (key, more) => {
    const init = { key, code: /^[a-z]$/i.test(key) ? `Key${key.toUpperCase()}` : key, bubbles: true, cancelable: true, ...more }
    const taken = !box().dispatchEvent(new KeyboardEvent('keydown', init))
    box().dispatchEvent(new KeyboardEvent('keyup', init))
    return taken
  }
  const act = {
    click([x, y]) {
      const at = document.elementFromPoint(x, y)
      if (!at) throw new Error('There is nothing to click')
      const init = { bubbles: true, cancelable: true, clientX: x, clientY: y }
      at.dispatchEvent(new MouseEvent('mousedown', init))
      at.closest('textarea, input, button, [tabindex], [contenteditable]')?.focus()
      at.dispatchEvent(new MouseEvent('mouseup', init))
      at.click()
    },
    type(text) {
      for (const letter of text) {
        if (press(letter)) continue
        const at = box()
        if ('value' in at) at.value += letter
        else at.textContent += letter
        at.dispatchEvent(new InputEvent('input', { bubbles: true, data: letter, inputType: 'insertText' }))
      }
    },
    press(chord) {
      const names = chord.split('+')
      const key = names.pop()
      const taken = press(key, { altKey: names.includes('Alt'), ctrlKey: names.includes('Control'), shiftKey: names.includes('Shift') })
      if (key !== 'Enter' || taken) return
      if (box().localName === 'input') box().form?.requestSubmit()
      else if (box().localName === 'textarea') box().value += '\n'
    },
  }
  const drawn = () => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done))))
  /** Where the cursor is in the message box, and its way back. */
  const typed = () => [...document.querySelectorAll('textarea, input:not([type]), input[type=text]')].find(node => node.getClientRects().length)
  const cursor = () => { const at = typed(); return at && { from: at.selectionStart, to: at.selectionEnd, has: document.activeElement === at } }
  const point = ({ from, to, has }) => { const at = typed(); if (has) at?.focus(); at?.setSelectionRange(from, to) }
  /** What had the keys last in the page. It forgets that itself when the tab takes them. */
  let had = null
  addEventListener('focusin', ({ target }) => { had = target }, true)
  /** Gives them back, and with them what was typed meanwhile. */
  const keys = (held = []) => {
    handing = -1e9
    // A page without the keys can have chosen who gets them, and no event says so. Else it is who had them last.
    const [chosen, seen] = [document.activeElement, it => it?.isConnected && it.getClientRects().length]
    const to = chosen !== document.body && seen(chosen) ? chosen : seen(had) ? had : typed()
    to?.blur()
    to?.focus()
    for (const key of held) {
      const at = document.activeElement
      // In the message box, which is a <textarea>, it would send what was not meant for it.
      if (key === 'Enter' || key === 'Escape') { if (at.localName === 'input') at.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })) }
      else if ('setRangeText' in at && (key.length === 1 || key === 'Backspace')) {
        const { selectionStart: from, selectionEnd: until } = at
        at.setRangeText(key === 'Backspace' ? '' : key, key === 'Backspace' && from === until ? Math.max(0, from - 1) : from, until, 'end')
        at.dispatchEvent(new InputEvent('input', { bubbles: true }))
      }
    }
    return !!to
  }
  /** Calls that wait for an answer, by number. */
  const calls = new Map()
  let called = 0
  const call = (target, request) => new Promise((resolve, reject) => {
    if (trial) return reject({ why: 'refused', text: 'Nothing is asked on trial.' })
    calls.set(++called, { resolve, reject })
    post({ call: { n: called, target: target ?? null, request: JSON.parse(JSON.stringify(request)) } })
  })
  const answered = ({ n, answer }) => { const it = calls.get(n); calls.delete(n); if (answer && 'ok' in answer) it?.resolve(answer.ok); else it?.reject(answer?.error ?? { why: 'uncertain', text: 'There was no answer.' }) }
  const asks = { answered, keys, count, control, textBox, drawn, cursor, point, alive: () => true, size: now => { document.documentElement.style.fontSize = `${now}px` }, ...trial ? act : {} }

  const take = {
    tell({ messages }) { if (typeof hear !== 'function') throw new Error('The page did not call rig.listen'); hear(messages) },
    ask: ({ what, value }) => asks[what](value),
  }
  addEventListener('message', event => {
    if (event.source !== parent || port || event.data !== 'rig') return
    event.stopImmediatePropagation()
    port = event.ports[0]
    port.onmessage = async ({ data }) => {
      try { post({ n: data.n, value: await take[data.t](data) ?? null }) } catch (error) { post({ n: data.n, error: String(error?.message ?? error).slice(0, 2000) }) }
    }
    for (const message of early.splice(0)) port.postMessage(message)
  })
  // A copy, as JSON would make.
  const send = message => post({ action: JSON.parse(JSON.stringify(message)) })
  const report = why => post({ fault: String(why).slice(0, 2000) })
  // A page runs nothing but files of its own. What another file did is an extension's of the browser, and no fault of the page. Without a file it is what its HTML asks for.
  const foreign = file => !!file && !file.startsWith(`${location.origin}/`)
  const extra = node => /^[a-z-]+-extension:/.test(node?.src || node?.href || '')
  // The first is no fault: the rest is observed a frame later.
  addEventListener('error', event => /^ResizeObserver loop/.test(event.message) || foreign(event.filename) || extra(event.target) || report(event.message
    ? `${event.message} (${event.filename}:${event.lineno})`
    : `Could not load ${event.target?.src || event.target?.href}`), true)
  addEventListener('unhandledrejection', ({ reason }) => report(`Unhandled rejection: ${reason?.stack || reason}`))
  addEventListener('securitypolicyviolation', event => foreign(event.sourceFile) || report(`${event.violatedDirective} does not allow ${event.blockedURI}`))
  Object.defineProperty(window, 'rig', { value: Object.freeze({
    listen(listener) { hear = listener; post({ ready: true }) },
    send,
    /** Asks the node for anything: `{ op: ... }` for the agent `target`, or for this machine without one. Fails with `{ text, why }`. */
    call,
  }) })
  parent.postMessage('rig', '*')
})()
