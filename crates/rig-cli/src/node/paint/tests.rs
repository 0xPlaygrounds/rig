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

/// Whether each word is what it should be. `-` is for one that nothing is said of.
fn says(named: &str, text: &str, all: &[(&str, &str)]) {
    let found = words(named, text);
    for (word, kind) in all {
        let is = found.iter().find(|(it, _)| it.trim() == *word);
        let is = is.map_or("-", |(_, kind)| *kind);
        assert_eq!(is, *kind, "{word:?} in {named}: {found:?}");
    }
}

#[test]
fn rust_has_lifetimes_generics_raw_strings_and_the_words_of_today() {
    let text = "#[derive(Debug)]\nstruct Reader<'a, T: Clone> { place: Option<&'a T> }\n\
        const MOST: usize = 1_000;\nasync fn go(raw: &str) -> Result<(), Error> {\n\
        let it = load(r#\"a \"b\" // c\"#).await; // note\n println!(\"{it}\"); call::<u8>(E::Full);\n}\n";
    says(
        "rust",
        text,
        &[
            ("#[derive(Debug)]", "attribute"),
            ("struct", "keyword"),
            ("Reader", "type"),
            ("'a", "parameter"),
            ("Clone", "type"),
            ("place", "property"),
            ("const", "keyword"),
            ("usize", "type"),
            ("1_000", "number"),
            ("async", "keyword"),
            ("go", "function"),
            ("Error", "type"),
            ("let", "keyword"),
            ("load", "function"),
            ("r#\"a \"b\" // c\"#", "string"),
            ("await", "keyword"),
            ("// note", "comment"),
            ("println!", "macro"),
            ("{it}", "escape"),
            ("call", "function"),
            ("it", "-"),
        ],
    );
}

#[test]
fn what_is_inside_a_string_or_another_language_is_its_own() {
    let js = "const a = `x ${b.map(it => it + 1)} y` // note\n";
    says(
        "js",
        js,
        &[
            ("`x", "string"),
            ("${", "escape"),
            ("map", "function"),
            ("1", "number"),
            ("y`", "string"),
            ("// note", "comment"),
        ],
    );
    let html = "<p class=\"a\">hi</p>\n<script>const a = `x ${b.map(it => it.size + 1)} y` // note</script>\n<style>p { color: red; margin: 0 2px }</style>";
    says(
        "html",
        html,
        &[
            ("class", "attribute"),
            ("\"a\"", "string"),
            ("const", "keyword"),
            ("map", "function"),
            ("color", "property"),
            ("2px", "number"),
            ("hi", "-"),
        ],
    );
    says(
        "md",
        "# Head\n\n```rust\nfn main() {}\n```\nfn\n",
        &[("fn", "keyword"), ("main", "function")],
    );
    let shell = "cat <<'EOF' > out\nlet x = $HOME\nEOF\ngit log \"$from\" # all\n";
    says(
        "bash",
        shell,
        &[
            ("cat", "function"),
            ("let x = $HOME", "string"),
            ("$from", "parameter"),
            ("git", "function"),
            ("# all", "comment"),
        ],
    );
    says(
        "json",
        "{\"name\": \"rig\", \"n\": null}",
        &[
            ("\"name\"", "property"),
            ("\"rig\"", "string"),
            ("null", "constant"),
        ],
    );
    says(
        "Cargo.toml",
        "[package]\nname = \"rig\" # note\n",
        &[
            ("package", "type"),
            ("name", "property"),
            ("\"rig\"", "string"),
            ("# note", "comment"),
        ],
    );
    says(
        "py",
        "def f(a):\n    return f\"x {len(a)}\"\n",
        &[("def", "keyword"), ("f", "function"), ("len", "function")],
    );
}

#[test]
fn what_nobody_knows_is_plain() {
    let mut painter = Painter::new();
    assert!(painter.paint("unheard-of", "let it = be(plain)").is_empty());
    assert!(painter.paint("notes.txt", "let it = be(plain)").is_empty());
    assert!(
        painter
            .paint("rust", &"let it = 1;\n".repeat(LONGEST / 12 + 1))
            .is_empty()
    );
}

/// Wherever it is cut, a text that grows gets the colors that it has as a whole.
#[test]
fn a_text_that_streams_ends_as_if_it_had_come_at_once() {
    let text = "/* a\n b */ fn f() -> u8 { \"é𝄞 \n two\".len() }\nlet s = r#\"\n//\"#;\n";
    let whole = Painter::new().paint("rust", text);
    assert!(!whole.is_empty());
    let mut painter = Painter::new();
    for (end, _) in text.char_indices() {
        let part = text.get(..end).unwrap_or_default();
        assert_eq!(
            painter.paint("rust", part),
            Painter::new().paint("rust", part),
            "{part:?}"
        );
    }
    assert_eq!(painter.paint("rust", text), whole);
    // The places are those of JavaScript, which counts such a note as two.
    let units: Vec<u16> = text.encode_utf16().collect();
    assert!(
        whole
            .iter()
            .all(|(from, to, _)| from < to && *to <= units.len())
    );
}

/// How long it takes: `--ignored --nocapture`, with optimization.
#[test]
#[ignore = "only to measure"]
fn measure() {
    let began = std::time::Instant::now();
    let _ = grammar("rust");
    println!("grammars: {:?}", began.elapsed());
    // The first time a grammar is used its patterns are made.
    for (named, text) in [
        (
            "html",
            "<p>a</p><script>const a = `x`</script><style>p { color: red }</style>",
        ),
        ("md", "# a\n```rust\nfn a() {}\n```\n```py\na = 1\n```\n"),
        ("bash", "git log | head -3 # a"),
        ("toml", "[a]\nb = 1"),
    ] {
        for what in ["first", "again"] {
            let began = std::time::Instant::now();
            let _ = words(named, text);
            println!("{named} {what}: {:?}", began.elapsed());
        }
    }
    for (named, file) in [
        ("rs", "src/node/daemon.rs"),
        ("js", "web/ui/app.js"),
        ("css", "web/ui/style.css"),
        ("Cargo.lock", "../../Cargo.lock"),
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
