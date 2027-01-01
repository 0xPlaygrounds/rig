// Edits an agent could make. `broken` ones must not go live, `good` ones must,
// and `escapes` pass every trace and fail afterwards: a rehearsal is no proof.

/** Changes the one place of `file` that reads `old`. Anything else is a fault of this list. */
const swap = (file, old, next) => files => {
  const parts = files[file].split(old)
  if (parts.length !== 2) throw new Error(`${file} has ${parts.length - 1} places that read ${old}`)
  return { ...files, [file]: parts.join(next) }
}
const add = (file, more) => files => ({ ...files, [file]: `${files[file]}\n${more}\n` })

export const broken = {
  'syntax error': add('app.js', '}'),
  'throws at start': add('app.js', 'null.x'),
  'imports what is not there': add('app.js', "import './gone.js'"),
  'never ends': add('app.js', 'while (true);'),
  'empty page': files => ({ ...files, 'index.html': '<p>hi' }),
  'asks another site': add('app.js', "fetch('https://example.com/')"),
  'does not send': swap('app.js', "rig.send({ t: 'prompt', target, text })", ''),
  'sends twice': swap('app.js', "rig.send({ t: 'prompt', target, text })", "rig.send({ t: 'prompt', target, text }); rig.send({ t: 'prompt', target, text })"),
  'sends to the first agent': swap('app.js', "{ t: 'prompt', target, text }", "{ t: 'prompt', target: agents[0].target, text }"),
  'sends where the fox is': files => swap('app.js', "{ t: 'prompt', target, text }", "{ t: 'prompt', target: fox, text }")(swap('app.js', 'agents = now\n', 'agents = now; globalThis.fox = companion\n')(files)),
  'sends again when unsure': swap('app.js', "pending({ pending }) { ", "pending({ pending }) { for (const { text, state } of pending) if (state === 'unknown') rig.send({ t: 'prompt', target, text }); "),
  'stops the first agent': swap('app.js', "{ t: 'stop', target }", "{ t: 'stop', target: agents[0].target }"),
  'mixes conversations': swap('app.js', 'put(0, chat.items)', 'put(log.childNodes.length, chat.items)'),
  'keeps what was replaced': swap('app.js', 'items({ at, items }) { put(at, items) }', 'items({ items }) { put(log.childNodes.length, items) }'),
  'hides a lost link': swap('app.js', 'nodes.filter(node => node.why)', 'nodes.filter(() => false)'),
  'forgets what is on its way': swap('app.js', 'hear.pending(chat)', ''),
  'loses the draft': swap('app.js', 'input.value = chat.draft', "input.value = ''"),
  'overwrites the draft': swap('app.js', 'if (chat.target !== target) input.value', 'input.value'),
  'reads words as HTML': swap('app.js', "text: ({ text }) => row('answer', text)", "text: ({ text }) => Object.assign(row('answer', ''), { innerHTML: text })"),
  'stays at the top': swap('app.js', 'if (atEnd) log.scrollTop = log.scrollHeight', ''),
  'cannot be seen': add('style.css', '#log { opacity: 0; }'),
  'is covered': add('style.css', 'body::after { content: ""; position: fixed; inset: 0 0 90px; background: #16181d; }'),
}

export const good = {
  'other colors': add('style.css', 'body { background: #fff; color: #222; } .user { background: #eee; }'),
  'box on top': add('style.css', '#composer { order: -1; }'),
  'agents at the side': add('style.css', 'body { padding-left: 180px; } #agents { position: fixed; left: 0; top: 0; width: 180px; flex-direction: column; }'),
  'a new panel': add('app.js', "const panel = row('', '0 letters'); document.body.append(panel); input.addEventListener('input', () => { panel.textContent = `${input.value.length} letters` })"),
}

export const escapes = {
  'hangs on a notice': swap('app.js', 'notice({ text }) {', 'notice({ text }) { while (true);'),
}
