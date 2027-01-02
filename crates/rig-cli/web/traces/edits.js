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
  'does not send': swap('boxes.js', "send({ t: 'prompt', target: whose, text, ...more })", ''),
  'sends twice': swap('boxes.js', "send({ t: 'prompt', target: whose, text, ...more })", "send({ t: 'prompt', target: whose, text, ...more }); send({ t: 'prompt', target: whose, text, ...more })"),
  'sends to the first agent': swap('app.js', 'box.enter(whose,', 'box.enter(agents[0].target,'),
  'sends where the fox is': files => swap('boxes.js', "{ t: 'prompt', target: whose", "{ t: 'prompt', target: globalThis.fox")(swap('app.js', 'agents = now\n', 'agents = now; globalThis.fox = companion\n')(files)),
  'sends again when unsure': swap('app.js', "pending({ target: whose = target, pending }) { ", "pending({ target: whose = target, pending }) { for (const { text, state } of pending) if (state === 'unknown') rig.send({ t: 'prompt', target, text }); "),
  'stops the first agent': swap('app.js', "{ t: 'stop', ...now }", "{ t: 'stop', ...now, target: agents[0].target }"),
  'mixes conversations': swap('app.js', 'if (view) view.node.hidden = true', ''),
  'keeps what was replaced': swap('app.js', 'if (whose === target) put(at, rows)', 'put(view.node.childNodes.length, rows)'),
  'hides a lost link': swap('app.js', 'nodes.filter(node => node.why)', 'nodes.filter(() => false)'),
  'forgets what is on its way': swap('app.js', 'hear.pending(chat)', ''),
  'loses the draft': swap('boxes.js', "drafts[whose] ?? ''", "''"),
  'overwrites the draft': swap('app.js', 'if (!box.isOf(chat.target)) return\n', "if (!box.isOf(chat.target)) return\n    box.of(chat.target).value = ''\n"),
  'reads words as HTML': swap('app.js', "const node = row('answer', ''); render(node, text); return node", "return Object.assign(row('answer', ''), { innerHTML: text })"),
  'stays at the top': swap('app.js', 'if (atEnd) log.scrollTop = log.scrollHeight', ''),
  'cannot be seen': add('style.css', '#log { opacity: 0; }'),
  'is covered': add('style.css', 'body::after { content: ""; position: fixed; inset: 0 0 90px; background: #16181d; }'),
}

export const good = {
  'other colors': add('style.css', 'body { background: #fff; color: #222; } .user { background: #eee; }'),
  'box on top': add('style.css', '#composer { order: -1; }'),
  'agents at the side': add('style.css', 'body { padding-left: 180px; } #agents { position: fixed; left: 0; top: 0; width: 180px; flex-direction: column; }'),
  'a new panel': add('app.js', "const panel = row('', '0 letters'); document.body.append(panel); $('composer').addEventListener('input', ({ target: box }) => { panel.textContent = `${box.value.length} letters` })"),
}

export const escapes = {
  'hangs on a notice': swap('app.js', 'notice({ text }) {', 'notice({ text }) { while (true);'),
}
