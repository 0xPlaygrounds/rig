"""python3 plant.py NAME: puts one fault into the product, to see whether a test notices it."""
import sys

TAB = "plugins/rig-node/src/tab.rs"
DESK = "crates/rig-nodes/src/page/desk.rs"
PAGE = "crates/rig-nodes/src/page.rs"
JS = "plugins/rig-node/web/tab/tab.js"
STREAM = "plugins/rig-node/web/tab/stream.js"
BOXES = "plugins/rig-node/web/ui/boxes.js"
APP = "plugins/rig-node/web/ui/app.js"
STAYS = [(PAGE, "        self.keep(|view| !view.is_on(node));\n", "")]
PLANTS = {
    "door-code-twice": [(TAB, "    inner.code = None;\n    inner.moved();\n    inner.asked.clear();\n", "    inner.moved();\n    inner.asked.clear();\n")],
    "door-proof-twice": [(TAB, "inner.asked.remove(asked?);", "inner.asked.get(asked?).cloned()?;")],
    "door-token-early": [
        (TAB, "    let Ok(body) = to_bytes(body, LARGEST).await else {\n", "    if path == \"/did\" && !allowed(&tab.lock(), &head.headers) {\n        return no(StatusCode::FORBIDDEN, \"Not allowed\");\n    }\n    let Ok(body) = to_bytes(body, LARGEST).await else {\n"),
        (TAB, "    if !allowed(&inner, headers) {\n        return Err(StatusCode::FORBIDDEN);\n    }\n", "    let _ = headers;\n"),
    ],
    "door-no-origin": [(TAB, ".get(\"sec-fetch-site\")\n            .is_some_and(", ".get(\"sec-fetch-site\")\n            .is_none_or(")],
    "use-twice": [(DESK, "let is_new = number > self.last;", "let is_new = true;"), (JS, "      const answer = await ask('did', batch,", "      await ask('did', batch, { 'x-rig-token': token })\n      const answer = await ask('did', batch,")],
    "use-other-agent": [(BOXES, "all.set(whose, Object.assign(make(whose), { value: drafts[whose] ?? '' }))", "all.set(whose, its.one ??= Object.assign(make(whose), { value: drafts[whose] ?? '' }))")],
    "use-draft-lost": [(STREAM, "  did(action, now) {\n", "  did(action, now) {\n    if (action.t === 'draft') return\n")],
    "use-removed-stays": STAYS,
    "tells-html": [(APP, "const node = row('answer', ''); render(node, text); return node", "return Object.assign(row('answer', ''), { innerHTML: text })")],
    "tells-keep-old": [(APP, "while (node.childNodes.length > at) node.lastChild.remove()", "while (node.childNodes.length > at + 1) node.lastChild.remove()")],
    "tells-loose-id": [(APP, "CSS.escape(id)", "id")],
    "frame-may-change": [(JS, "function asked(action) {\n", "function asked(action) {\n  if (action.use || action.t === 'use') change(pages.at(-1))\n")],
    "frame-html": [(JS, "  bar.replaceChildren(text,", "  bar.innerHTML = text\n  bar.append(")],
    "frame-stuck": [(JS, "  stream.did(action, Date.now())\n", "  if (action.t === 'use') under = true\n  stream.did(action, Date.now())\n")],
    "page-removed-stays": STAYS,
    "page-goes-again": [(PAGE, "            Ok(Reply::Rejected(Reject::Uncertain)) => {\n                out.entered = 0;\n", "            Ok(Reply::Rejected(Reject::Uncertain)) => {\n")],
    "page-older-wrong": [(PAGE, ".get(..above)", ".get(..above.max(2) - 1)")],
}
for file, old, new in PLANTS[sys.argv[1]]:
    text = open(file).read()
    assert text.count(old) == 1, (file, old, text.count(old))
    open(file, "w").write(text.replace(old, new))
