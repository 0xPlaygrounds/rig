// Files travel to the owner before Enter. Only its sealed IDs go into the
// numbered stream, with the text, in the order the person chose them.
import { element } from './markdown.js'

const LIMIT = 8 * 1024 * 1024
const CHUNK = 30 * 1024

async function upload(page, target, file, entry) {
  const id = crypto.randomUUID()
  let at = 0
  do {
    const bytes = new Uint8Array(await file.slice(at, at + CHUNK).arrayBuffer())
    if (entry.removed) return
    const more = at + bytes.length < file.size
    const data = btoa(String.fromCharCode(...bytes))
    const result = await page.call(target, { op: 'put', id, name: file.name, kind: file.type, at, more, data })
    if (result.at !== at + bytes.length || !more && !result.id) throw new Error('Incomplete upload')
    at = result.at
    if (!more) entry.id = result.id
  } while (at < file.size)
}

async function picture(page, node, target) {
  let data = ''
  while (node.isConnected && page.target === target) {
    const part = await page.call(target, { op: 'image', row: node.dataset.id, at: data.length })
    data += part.data
    if (!part.more) {
      node.replaceChildren(element('img', { alt: 'Attached picture', src: `data:${part.kind};base64,${data}` }))
      return
    }
    if (!part.data || data.length > 2 * LIMIT) return
  }
}

export function files(page) {
  const picker = element('input', { type: 'file', multiple: true, hidden: true })
  const choose = element('button', { type: 'button', title: 'Attach files', ariaLabel: 'Attach files', textContent: '+' })
  const tray = page.row('', '')
  tray.id = 'attached'
  page.$('line').before(tray)
  page.$('send').after(choose, picker)
  let picking
  choose.onclick = () => { picking = page.target; picker.click() }
  picker.onchange = () => { if (picking === page.target) add(picker.files); picker.value = ''; page.line?.focus() }
  function mark() {
    choose.hidden = !page.target
    tray.replaceChildren(...(page.line?.uploads ?? []).map(entry => entry.button))
  }
  function add(files) {
    const { line, target } = page
    if (!line) return
    const list = line.uploads ??= []
    const changed = () => { page.send({ t: 'files', target, count: list.length }); mark() }
    line.sentFiles = () => { list.length = 0; changed() }
    for (const file of files) {
      if (list.length >= 8 || file.size > LIMIT) { page.notice('Attach at most eight files, each up to 8 MiB.'); continue }
      const button = element('button', { type: 'button', title: `Remove ${file.name}`, textContent: `${file.name} …` })
      const entry = { button }
      list.push(entry)
      button.onclick = () => { entry.removed = true; list.splice(list.indexOf(entry), 1); changed(); line.focus() }
      upload(page, target, file, entry).then(() => {
        button.className = 'ready'
        button.textContent = `${file.name} ×`
      }, error => {
        button.className = 'failed'
        button.textContent = `${file.name}: ${error.text ?? error.message} ×`
      })
    }
    changed()
  }
  for (const name of ['paste', 'drop', 'dragover']) document.addEventListener(name, event => {
    const data = event.clipboardData ?? event.dataTransfer
    if (!data?.types.includes('Files') && !data?.files.length) return
    event.preventDefault()
    if (name !== 'dragover') add(data.files)
  })
  const visible = new IntersectionObserver(entries => {
    for (const { target: node, isIntersecting } of entries) if (isIntersecting) {
      visible.unobserve(node)
      picture(page, node, page.target).catch(() => { node.textContent = '[picture unavailable]' })
    }
  }, { root: page.$('log') })
  mark()
  return {
    mark,
    row({ kind, text }, node) {
      if (kind === 'notice' && text === '[image]' && page.call) visible.observe(node)
    },
  }
}
