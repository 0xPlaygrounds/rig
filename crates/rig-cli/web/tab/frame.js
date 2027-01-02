// Runs before the page's scripts and takes the port the tab gives it. Browser
// policies limit connections but do not isolate a frame from the network.
(() => {
  // This covers this window, not any child frames.
  for (const name of Object.getOwnPropertyNames(window).filter(name => /RTC/.test(name))) Object.defineProperty(window, name, { value: undefined, writable: false, configurable: false })
  // Keep the port, the clock and the way back independent of changes to the page's prototypes.
  const method = fn => Function.prototype.call.bind(fn)
  const accessor = (type, name, kind = 'get') => method(Object.getOwnPropertyDescriptor(type.prototype, name)[kind])
  const key = accessor(KeyboardEvent, 'key'), ctrl = accessor(KeyboardEvent, 'ctrlKey'), composing = accessor(KeyboardEvent, 'isComposing')
  const source = accessor(MessageEvent, 'source'), data = accessor(MessageEvent, 'data'), ports = accessor(MessageEvent, 'ports')
  const stop = method(Event.prototype.stopImmediatePropagation)
  const receive = accessor(MessagePort, 'onmessage', 'set'), write = method(MessagePort.prototype.postMessage)
  const now = performance.now.bind(performance), tab = parent
  const { parse, stringify } = JSON
  const copy = value => parse(stringify(value))
  const Reply = Promise, text = String, slice = method(String.prototype.slice)
  const brief = value => slice(text(value), 0, 2000)
  const early = Object.create(null)
  let pending = 0, port = null, hear = null
  // Stop here too: a tab already behind may not notice the rate at which the page sends.
  const FLOOD = 500
  let since = now(), said = 0
  const post = message => {
    if (said > FLOOD) return
    const time = now()
    if (time - since > 1000) { since = time; said = 0 }
    if (++said > FLOOD) message = { flood: true }
    if (port) write(port, message); else early[pending++] = message
  }

  // Listen before the page, even one that takes every key for itself.
  let prefix = false
  addEventListener('keydown', event => {
    if (!event.isTrusted || composing(event)) return
    const name = key(event)
    if (name === 'Control' || name === 'Shift' || name === 'Alt' || name === 'Meta') return
    if (prefix && name === 'b' && !ctrl(event)) post({ action: { t: 'back' } })
    prefix = ctrl(event) && name === 'b' && !prefix
  }, true)
  addEventListener('blur', () => { prefix = false })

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
  /** Calls that wait for an answer, by number. */
  const calls = Object.create(null)
  let called = 0
  const call = (target, request) => new Reply((resolve, reject) => {
    if (trial) return reject({ why: 'refused', text: 'Nothing is asked on trial.' })
    calls[++called] = { resolve, reject }
    post({ call: { n: called, target: target ?? null, request: copy(request) } })
  })
  const answered = ({ n, answer }) => { const it = calls[n]; delete calls[n]; if (answer && 'ok' in answer) it?.resolve(answer.ok); else it?.reject(answer?.error ?? { why: 'uncertain', text: 'There was no answer.' }) }
  const asks = { answered, count, control, textBox, drawn, cursor, point, alive: () => true, size: now => { document.documentElement.style.fontSize = `${now}px` }, ...trial ? act : {} }

  const take = {
    tell({ messages }) { if (typeof hear !== 'function') throw new Error('The page did not call rig.listen'); hear(messages) },
    ask: ({ what, value }) => asks[what](value),
  }
  addEventListener('message', event => {
    if (port || !event.isTrusted || source(event) !== tab || data(event) !== 'rig') return
    stop(event)
    port = ports(event)[0]
    receive(port, async event => {
      const request = data(event)
      try { post({ n: request.n, value: await take[request.t](request) ?? null }) } catch (error) { post({ n: request.n, error: brief(error?.message ?? error) }) }
    })
    for (let i = 0; i < pending; i++) { write(port, early[i]); delete early[i] }
  })
  // A copy, as JSON would make.
  const send = message => post({ action: copy(message) })
  const report = why => post({ fault: brief(why) })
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
