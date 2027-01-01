"""python3 plant.py NAME: puts one fault into the page, to see whether `person.rs` notices it."""
import sys

DESK = "crates/rig-nodes/src/page/desk.rs"
PAGE = "crates/rig-nodes/src/page.rs"
STREAM = "plugins/rig-node/web/tab/stream.js"
BOXES = "plugins/rig-node/web/ui/boxes.js"
HEAD = "        let mut out = self.all.get_mut(key)?.out.iter_mut();\n        out.find(|out| out.end.is_none())\n"
PLANTS = {
    "1-overtakes": [(DESK, HEAD, HEAD.replace("out.end.is_none()", "out.end.is_none() && !out.tried"))],
    "2-older-tab-writes": [(STREAM, "held: [], said: 0 })", "held: globalThis.shared ??= [], said: 0 })")],
    "3-one-box": [(BOXES, "all.set(whose, Object.assign(make(whose), { value: drafts[whose] ?? '' }))", "all.set(whose, its.one ??= Object.assign(make(whose), { value: drafts[whose] ?? '' }))")],
    "4-lost-choice": [(BOXES, "      send({ t: 'show', target: whose })\n", "")],
    "5-nobody-in-sight": [(PAGE, "        if self.desk.shown.is_none() {\n", "        if self.desk.shown.is_none() && self.now == 0 {\n")],
    "6-after-a-night": [(DESK, "now.saturating_sub(self.entered) > MINUTE", "self.entered == 0 && now > MINUTE")],
    "7-arrived-for-ever": [(PAGE, "            if through.run != at.run {\n", "            if through.run != at.run && self.now == 0 {\n")],
    "8-past-the-unknown": [(DESK, HEAD, HEAD.replace("out.end.is_none()", "out.end.is_none() && out.entered != 0"))],
    "9-number-twice": [(DESK, "let is_new = number > self.last;", "let is_new = number >= self.last;")],
    "10-late-number": [(STREAM, "last >= this.said && this.held", "last >= 0 && this.held")],
}
for file, old, new in PLANTS[sys.argv[1]]:
    text = open(file).read()
    assert text.count(old) == 1, (file, old, text.count(old))
    open(file, "w").write(text.replace(old, new))
