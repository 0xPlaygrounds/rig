// The hard places of code, by the painter that ships. run.js plays them.
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { KINDS } from './ui/code.js'

const PLACES = [
  ['rust', '#[derive(Debug)]\nstruct Reader<\'a, T: Clone> { place: Option<&\'a T> }\nconst MOST: usize = 1_000;\nasync fn go(raw: &str) -> Result<(), Error> {\n  let it = load(r#"a "b" // c"#).await; // note\n  println!("{it}"); self.x; call::<u8>(1);\n}\n', { struct: 'keyword', Reader: 'type', Clone: 'type', const: 'keyword', usize: 'type', '1_000': 'number', async: 'keyword', go: 'function', Error: 'type', let: 'keyword', load: 'function', await: 'keyword', note: 'comment', println: 'macro', call: 'function', self: 'keyword', derive: 'attribute' }],
  ['js', 'const a = `x ${b.map(it => it + 1)} y${z}` // note\nnew WeakMap()\n', { const: 'keyword', x: 'string', map: 'function', 1: 'number', y: 'string', z: null, note: 'comment', WeakMap: 'type' }],
  ['html', '<p class="a">hi</p>\n<script>\nconst c = `x ${b.map(it => it.size + 1)}`\n</script>\n<style>\np { color: red; margin: 0 2px }\n</style>', { class: 'attribute', hi: null, const: 'keyword', map: 'function', color: 'property', script: 'tag' }],
  ['md', '# Head\n\n```rust\nfn main() {}\n```\n', { fn: 'keyword', main: 'function' }],
  ['bash', "cat <<'EOF' > out\nlet x = $HOME\nEOF\nwhile true; do git log \"$from\"; done # all\n", { cat: 'function', let: 'string', from: 'parameter', git: 'function', while: 'keyword', all: 'comment' }],
  ['json', '{"name": "rig", "n": [1, null]}', { name: 'property', rig: 'string', 1: 'number', null: 'constant' }],
  ['Cargo.lock', '[package]\nname = "rig" # note\n', { package: 'type', name: 'property', rig: 'string', note: 'comment' }],
  ['src/a.py', 'def f(a):\n    return f"x {len(a)}" if a is None else 2\n', { def: 'keyword', len: 'function', is: 'keyword', None: 'constant', 2: 'number' }],
  ['yaml', 'a: "b"\nc: [1, true]\n', { a: 'property', b: 'string', 1: 'number', true: 'constant' }],
  ['unheard-of', 'let it = be(plain)', { let: null }],
  ['notes.txt', 'let it = be(plain)', { let: null }],
]

/** What is wrong, or null. */
export async function colors() {
  const pack = await readFile(new URL('shiki.pack', import.meta.url))
  const folder = await mkdtemp(join(tmpdir(), 'rig-shiki-'))
  const wrong = []
  try {
    let at = pack.indexOf(10) + 1
    for (const [name, length] of JSON.parse(pack.subarray(0, at))) { await writeFile(join(folder, name), gunzipSync(pack.subarray(at, at + length))); at += length }
    await writeFile(join(folder, 'package.json'), '{"type":"module"}')
    const { paint } = await import(join(folder, 'painter.js'))
    for (const [named, text, words] of PLACES) {
      const pieces = await paint(named, text)
      for (const [word, kind] of Object.entries(words)) {
        const from = text.search(new RegExp(`(?<![\\w$])${word}(?!\\w)|(?<=\\$)${word}(?!\\w)`))
        const is = pieces.find(([a, b]) => a <= from && from < b)
        if ((is ? KINDS[is[2]] : null) !== kind) wrong.push(`${word} in ${named} is ${is ? KINDS[is[2]] : 'plain'}, and not ${kind ?? 'plain'}`)
      }
    }
    // Wherever it is cut, a text that grows gets the colors that it has as a whole.
    const text = '/* a\n b */ fn f() -> u8 { "é𝄞 \n two".len() }\nlet s = r#"\n//"#;\n'
    const whole = JSON.stringify(await paint('rust', text))
    for (let end = 1; end < text.length; end++) await paint('rust', text.slice(0, end))
    if (JSON.stringify(await paint('rust', text)) !== whole) wrong.push('a text that streams has other colors than one that came at once')
    return wrong.length ? wrong.join('; ') : null
  } finally { await rm(folder, { recursive: true }) }
}
