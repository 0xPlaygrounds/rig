use super::*;

/// The words of `text` with what they are.
fn words(named: &str, text: &str) -> Vec<(String, &'static str)> {
    let Some(syntax) = grammar(named) else {
        return Vec::new();
    };
    let units: Vec<u16> = text.encode_utf16().collect();
    let pieces = Painted::new(syntax).go_on(text).unwrap_or_default();
    let words = pieces.into_iter().filter_map(|(from, to, kind)| {
        let word = String::from_utf16_lossy(units.get(from..to)?);
        Some((word, *KINDS.get(usize::from(kind))?))
    });
    words.collect()
}

/// What the grammars say of the hard places, to read: `--ignored --nocapture`.
#[test]
#[ignore = "only to look at"]
fn look() {
    for (named, text) in [
        (
            "rust",
            "#[derive(Debug)]\n/// Docs\npub struct Reader<'a, T: Clone> { place: Option<&'a str>, n: u32 }\nconst MAX: usize = 1_000;\nimpl<'a> Reader<'a> {\n    async fn go(&mut self, to: f64) -> Result<(), Error> {\n        let raw = r#\"a \"quoted\" // no comment\"#;\n        println!(\"{to:?}\\n {}\", self.place.unwrap_or('x'));\n        unsafe { call::<Vec<u8>>(b'\\n', to as i32)?; }\n        Ok(())\n    }\n}\n",
        ),
        (
            "js",
            "const a = `x ${b.map(it => it.size + 1)} y`\nclass A extends B { async go(x) { return await fetch('u', { n: 1, t: true }) } }\n// end\n",
        ),
        (
            "ts",
            "export function f<T>(a: string, b?: Map<T, number>): void { const x = a as unknown }\n",
        ),
        (
            "bash",
            "cat <<'EOF' > out.txt\nlet x = $HOME\nEOF\nfor f in *.rs; do grep -n \"a $f\" \"$f\" | head -3 && echo ok; done # end\n",
        ),
        (
            "toml",
            "[package]\nname = \"rig\" # note\nn = 3\non = true\nlist = [\"a\", 1.5]\n",
        ),
        (
            "json",
            "{\"name\": \"rig\", \"n\": [1, true, null], \"s\": \"a\\n\"}\n",
        ),
        (
            "py",
            "@dec\ndef f(a, b=1):\n    \"\"\"Docs\"\"\"\n    return f\"x {a.b!r} {len(b)}\" if a is None else 2\n",
        ),
        (
            "html",
            "<p class=\"a\">hi</p><script>const a = 1 // x\n</script><style>p { color: red }</style>\n",
        ),
        (
            "md",
            "# Head\n\nText `code` **bold**\n\n```rust\nfn main() { let x = 1; }\n```\n",
        ),
        (
            "css",
            "/* c */ .row > b:hover { color: #fff; margin: 0 2px; --x: var(--y); }\n",
        ),
    ] {
        println!("== {named}");
        for (word, kind) in words(named, text) {
            print!("{}‹{kind}› ", word.escape_debug());
        }
        println!();
    }
}

#[test]
#[ignore = "only to look at"]
fn scopes() {
    for (named, text) in [
        (
            "rust",
            "async fn a() { x.await; call::<u8>(E::Ok); Foo::new(Bar { a: 1 }) }\n",
        ),
        ("json", "{\"name\": 1}\n"),
        ("bash", "x=\"a $f ${g}\"; git log --oneline $HOME\n"),
        ("toml", "a.b = 1\n"),
        ("yaml", "a: b\nc: [1, \"x\"]\n"),
    ] {
        let Some(syntax) = grammar(named) else {
            continue;
        };
        let (mut parser, mut stack, mut at) = (ParseState::new(syntax), ScopeStack::new(), 0);
        println!("== {named}");
        for (to, change) in parser.parse_line(text, &SYNTAXES).unwrap_or_default() {
            println!("  {:?} {stack}", text.get(at..to).unwrap_or_default());
            at = to;
            let _ = stack.apply(&change);
        }
    }
}

/// How long it takes: `--ignored --nocapture`, with optimization.
#[test]
#[ignore = "only to measure"]
fn measure() {
    let began = std::time::Instant::now();
    let _ = grammar("rust");
    println!("grammars: {:?}", began.elapsed());
    for (named, file) in [
        ("rs", "src/node/daemon.rs"),
        ("js", "web/ui/app.js"),
        ("css", "web/ui/style.css"),
        ("lock", "../../Cargo.lock"),
        ("py", "../../scripts/daemon/person.py"),
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        let text = rig_harness_protocol::fs::read_to_string(path).unwrap_or_default();
        let Some(syntax) = grammar(named) else {
            println!("{file}: no grammar");
            continue;
        };
        for what in ["first", "again"] {
            let began = std::time::Instant::now();
            let pieces = Painted::new(syntax).go_on(&text).unwrap_or_default();
            let took = began.elapsed();
            println!(
                "{file} {what}: {} lines, {} KB, {} pieces, {took:?}",
                text.lines().count(),
                text.len() / 1024,
                pieces.len()
            );
        }
        // As it streams: 200 steps, each asked for whole.
        let mut painted = Painted::new(syntax);
        let (mut most, mut all) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for step in 1..=200 {
            let mut end = text.len() * step / 200;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let began = std::time::Instant::now();
            let _ = painted.go_on(text.get(..end).unwrap_or_default());
            let took = began.elapsed();
            most = most.max(took);
            all += took;
        }
        println!(
            "  streaming in 200 steps: {:?} each, {most:?} at most",
            all / 200
        );
    }
}
