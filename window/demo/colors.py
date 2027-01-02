"""A picture of code in the page, from real files of this repository: colors.py OUT. Needs Playwright and `rig` beside it."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
import demo

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def part(path, begins, count):
    lines = (ROOT/path).read_text().split('\n')
    at = next(i for i, line in enumerate(lines) if begins in line)
    return '\n'.join(lines[at:at + count])


def call(id, tool, text, **given):
    return demo.row(id, 'tool', text, call=dict(tool=tool, arguments=json.dumps(given), status='done'))


PAINT = 'crates/rig-cli/src/node/tab.rs'
RUST = part(PAINT, '/// A file of [`SHIKI`], compressed.', 9) + '\n\n' + part(PAINT, '/// The files in `dir`, if there are any.', 8)
SHELL = 'for file in $(git diff --name-only "$base"...HEAD -- \'*.rs\'); do rustfmt --edition 2024 --check "$file" || bad=1; done  # all of them'
OLD = '        for line in text.get(self.done..)?.lines() {\n            let units = paint(&mut self.parser, line, self.done)?;\n            self.done += line.len();'
NEW = '        for line in text.get(self.done.0..)?.split_inclusive(\'\\n\') {\n            let units = paint(&mut self.parser, &mut self.stack, line, self.done.1)?;\n            self.done = (self.done.0 + line.len(), self.done.1 + units);'
DIFF = 'diff --git a/window/demo/demo.py b/window/demo/demo.py\n--- a/window/demo/demo.py\n+++ b/window/demo/demo.py\n@@ -113,7 +113,7 @@ class Session(threading.Thread):\n         op = request["op"]\n-        if op == "List":\n-            return {"Agents": {"session": self.id, "agents": self.list()}}\n+        if op in ("List", "ListAbout"):\n+            return {"Agents": {"session": self.id, "agents": self.list(op == "ListAbout")}}\n         kind, args = next(iter(op.items()))\n[exit code 0]'
TOML = part('crates/rig-cli/Cargo.toml', '[package]', 5) + '\n\n' + part('crates/rig-cli/Cargo.toml', '[features]', 5)
FIRST = [demo.row('1', 'user', 'Paint what streams without starting over'),
         demo.row('2', 'agent', f'It keeps the parser after the last whole line and goes on from there:\n\n```rust\n{RUST}\n```'),
         call('3', 'edit', 'edited', path=PAINT, edits=[dict(old_text=OLD, new_text=NEW)]),
         call('4', 'shell', '[exit code 0]', command=SHELL),
         call('5', 'read', TOML, path='crates/rig-cli/Cargo.toml')]
HARD = """```html
<p class="a">hi</p>
<script>const a = `x ${b.map(it => it.size + 1)} y` // note</script>
<style>p { color: red; margin: 0 2px }</style>
```

```bash
cat <<'EOF' > out.txt
let x = $HOME
EOF
git log --oneline "$from..$to" | head -3
```

```rust
#[derive(Debug)]
struct Reader<'a, T: Clone> { place: Option<&'a T> }
async fn go(raw: &str) -> Result<(), Error> { println!("{raw:?}\\n"); load(r#"a "b" // c"#).await }
```

```json
{"name": "rig", "sizes": [1, 2.5, null], "on": true, "text": "a\\nb"}
```

```unheard-of
let it = be(plain)
```

```python
@dec
def f(a, b=1):
    \"\"\"Docs\"\"\"
    return f"x {a.b!r} {len(b)}" if a is None else 2"""
SECOND = [demo.row('1', 'user', 'The hard places'), call('2', 'shell', DIFF, command='git diff window/demo/demo.py'), demo.row('3', 'agent', HARD)]


def main():
    real = demo.sessions
    def sessions():
        all = real()
        all[0].agents[0].rows, all[1].agents[0].rows = FIRST, SECOND
        return all
    demo.sessions = sessions
    with demo.up() as address, sync_playwright() as pw:
        for kind in ('chromium', 'firefox'):
            browser = getattr(pw, kind).launch()
            page = browser.new_page(viewport=dict(width=1512, height=982))
            page.on('pageerror', lambda why: print('PAGE ERROR', why, flush=True))
            page.on('console', lambda said: said.type == 'error' and print('CONSOLE', said.text, flush=True))
            page.goto(address if kind == 'chromium' else Path(demo.ask({'open': 'current'})).as_uri(), wait_until='commit')
            frame = page.frame_locator('iframe.shown')
            frame.locator('#agents button').nth(7).wait_for(timeout=20000)
            for at, name in ((0, 'code'), (1, 'hard')):
                frame.locator('#agents button').nth(at).click()
                page.wait_for_timeout(500)
                frame.locator('body').evaluate("() => document.querySelectorAll('.chat:not([hidden]) .tool .head[aria-expanded=false]').forEach(it => it.click())")
                page.wait_for_timeout(4000)
                page.screenshot(path=out/f'{name}-{kind}.png')
                print('SHOT', name, kind, frame.locator('body').evaluate("() => [...CSS.highlights].map(([name, it]) => name + ' ' + it.size).join(', ')"))
            copied = frame.locator('body').evaluate("() => { const it = document.querySelector('.chat:not([hidden]) pre code'); const s = getSelection(); s.selectAllChildren(it); return s.toString() === it.textContent }")
            print('copies plain text:', copied)
            browser.close()


main()
