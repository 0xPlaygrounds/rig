// What a driver offers of a page, over the few things an engine has: to run a
// function in the page, and the keys and the mouse of a person in `view`.
import { sleep, within } from '../seam/play.js'

export const START = 5000
export const ANSWER = 3000

/** Runs in the page: where `word` is laid out, and where it can be read now. */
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

/** Runs in the page: its text by element, what is laid out at all and what can be read now. */
function screen() {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  const [laid, readable] = [[], []]
  while (walker.nextNode()) {
    const node = walker.currentNode
    const text = node.data.trim()
    const range = document.createRange()
    range.selectNodeContents(node)
    const boxes = [...range.getClientRects()].filter(({ width, height }) => width && height)
    if (!text || !boxes.length) continue
    laid.push(text)
    let opacity = 1
    for (let at = node.parentElement; at; at = at.parentElement) opacity *= Number(getComputedStyle(at).opacity)
    const seen = boxes.some(({ x, y, width, height }) => {
      const top = document.elementFromPoint(x + width / 2, y + height / 2)
      return top && node.parentElement.contains(top)
    })
    if (seen && opacity > .2) readable.push(text)
  }
  return { laid, readable }
}

/** Runs in the page: the middle of the smallest control labelled with all of `words`. */
function control(words) {
  const found = [...document.querySelectorAll('button, a, summary, [role=button], [role=tab], [role=option], [role=menuitem]')]
    .map(node => ({ node, box: node.getBoundingClientRect(), label: `${node.innerText} ${node.ariaLabel ?? ''} ${node.title}` }))
    .filter(({ node, box, label }) => box.width && box.height && !node.disabled && words.every(word => label.includes(word)))
    .sort((a, b) => a.box.width * a.box.height - b.box.width * b.box.height)[0]
  return found && [found.box.x + found.box.width / 2, found.box.y + found.box.height / 2]
}

/** Runs in the page: the first text box a person could see, and what it holds. */
function textBox() {
  for (const node of document.querySelectorAll('textarea, input:not([type]), input[type=text], [contenteditable]')) {
    const { x, y, width, height } = node.getBoundingClientRect()
    if (!node.disabled && width > 20 && height > 5) return { at: [x + width / 2, y + height / 2], text: node.value ?? node.innerText }
  }
  return null
}

/** `marked()` is the last mark of settle() that came back. */
export function pageOf({ said, faults, evaluate, view, close, context, marked, tell }) {
  const ask = (run, value) => within(ANSWER, evaluate(run, value), 'The page did not answer')
  const find = async () => await ask(textBox) ?? Promise.reject(new Error('There is no text box'))
  let marks = 0
  const page = {
    said, close, view, context,
    fault() { if (faults.length) throw new Error(faults[0]) },
    tell: messages => tell ? within(ANSWER, tell(messages), 'The page did not answer') : ask(messages => window.__take(messages), JSON.stringify(messages)),
    count: word => ask(count, word),
    /** As it is once drawn: a row that was just added cannot be hit before. */
    async screen() { await page.settle(); return ask(screen) },
    /** What a page asks for goes out in order, so all before the mark is here when it is. */
    async settle() {
      const mark = ++marks
      await ask(n => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(() => { window.rig.send({ t: 'mark', n }); done() })))), mark)
      for (const end = performance.now() + ANSWER; marked() < mark; await sleep(5)) if (performance.now() > end) throw new Error(`What it asks for does not arrive (${ANSWER} ms)`)
    },
    async press(words) {
      const at = await ask(control, words)
      if (!at) throw new Error(`Nothing is labelled ${words.join(' ')}`)
      await within(ANSWER, view.mouse.click(...at), 'The page did not take a click')
    },
    key: chord => within(ANSWER, view.keyboard.press(chord), 'The page did not take the keys'),
    async write(text) {
      const { at } = await find()
      await within(ANSWER, view.mouse.click(...at), 'The page did not take a click')
      await within(ANSWER, view.keyboard.type(text), 'The page did not take the keys')
    },
    async enter() {
      const { at } = await find()
      await within(ANSWER, view.mouse.click(...at), 'The page did not take a click')
      await within(ANSWER, view.keyboard.press('Enter'), 'The page did not take the keys')
    },
    box: async () => (await find()).text,
  }
  return page
}
