//! What each piece of code is, for the page to color: bat's grammars, as in the terminal
//! view. The page has the text already and gets only places and kinds, so it stays plain
//! text there. A text that goes on from one painted lately, as an answer that streams,
//! is parsed from where that one ended.

use std::path::Path;
use std::sync::LazyLock;

use syntect::parsing::{ParseState, Scope, ScopeStack, SyntaxReference, SyntaxSet};

static SYNTAXES: LazyLock<SyntaxSet> = LazyLock::new(two_face::syntax::extra_newlines);

/// The kinds, by the number that stands for them. style.css has a color for each.
pub(super) const KINDS: [&str; 14] = [
    "comment",
    "string",
    "escape",
    "number",
    "constant",
    "keyword",
    "operator",
    "type",
    "function",
    "macro",
    "attribute",
    "property",
    "parameter",
    "tag",
];

/// How scopes begin, and their kind. The first that fits counts, so what is special comes
/// before what is general.
const SCOPES: &[(&str, &str)] = &[
    ("comment", "comment"),
    ("punctuation.definition.comment", "comment"),
    ("meta.mapping.key", "property"),
    ("meta.structure.dictionary.key", "property"),
    ("constant.character.escape", "escape"),
    ("constant.other.placeholder", "escape"),
    ("punctuation.section.interpolation", "escape"),
    ("punctuation.definition.template-expression", "escape"),
    ("string.unquoted", "string"),
    ("string", "string"),
    ("punctuation.definition.string", "string"),
    ("constant.numeric", "number"),
    ("constant", "constant"),
    ("variable.language", "keyword"),
    ("support.constant", "constant"),
    ("keyword.other.unit", "number"),
    ("keyword.operator.word", "keyword"),
    ("keyword.operator", "operator"),
    ("keyword", "keyword"),
    ("storage.modifier.lifetime", "parameter"),
    ("entity.name.lifetime", "parameter"),
    ("storage.modifier", "keyword"),
    ("storage.type.function", "keyword"),
    ("storage.type.class", "keyword"),
    ("storage.type.struct", "keyword"),
    ("storage.type.enum", "keyword"),
    ("storage.type.trait", "keyword"),
    ("storage.type.impl", "keyword"),
    ("storage.type.module", "keyword"),
    ("storage.type.type", "keyword"),
    ("storage.type.js", "keyword"),
    ("storage.type.ts", "keyword"),
    ("storage.type.string", "string"),
    ("storage.type", "type"),
    ("storage", "keyword"),
    ("entity.name.macro", "macro"),
    ("support.macro", "macro"),
    ("entity.name.function", "function"),
    ("support.function", "function"),
    ("variable.function", "function"),
    ("entity.name.tag.toml", "property"),
    ("entity.name.tag.yaml", "property"),
    ("entity.name.tag", "tag"),
    ("entity.other.attribute-name", "attribute"),
    ("variable.annotation", "attribute"),
    ("meta.annotation", "attribute"),
    ("entity.name.section", "function"),
    ("entity.name", "type"),
    ("entity.other.inherited-class", "type"),
    ("support.type.property-name", "property"),
    ("support.type", "type"),
    ("support.class", "type"),
    ("variable.parameter", "parameter"),
    ("variable.other.member", "property"),
    ("variable.other.readwrite.member", "property"),
    ("punctuation.definition.variable", "parameter"),
    ("variable.other.readwrite.shell", "parameter"),
];

/// [`SCOPES`] as the parser compares them.
static RULES: LazyLock<Vec<(Scope, u8)>> = LazyLock::new(|| {
    let rules = SCOPES.iter().filter_map(|(begins, kind)| {
        let kind = KINDS.iter().position(|it| it == kind)?;
        Some((Scope::new(begins).ok()?, u8::try_from(kind).ok()?))
    });
    rules.collect()
});

/// Where the code of a template begins: what is around it says nothing of what is in it.
static INNER: LazyLock<Vec<Scope>> = LazyLock::new(|| {
    let inner = [
        "meta.interpolation",
        "meta.template.expression",
        "source",
        "text",
    ];
    inner.iter().filter_map(|it| Scope::new(it).ok()).collect()
});

/// A piece of the text, in UTF-16 units as JavaScript counts, and what it is.
pub(super) type Piece = (usize, usize, u8);

/// The grammar for the name of a language or the ending of a file, or for a path.
pub(super) fn grammar(named: &str) -> Option<&'static SyntaxReference> {
    let named = match named.trim() {
        it if it.ends_with("Cargo.lock") || it.ends_with("uv.lock") => "toml",
        "jsonl" | "json5" => "json",
        it => it,
    };
    let path = Path::new(named);
    let by = |it: Option<&std::ffi::OsStr>| SYNTAXES.find_syntax_by_extension(it?.to_str()?);
    let found = SYNTAXES
        .find_syntax_by_token(named)
        .or_else(|| by(path.extension()))
        .or_else(|| by(path.file_name()));
    found.filter(|it| it.name != "Plain Text")
}

/// A text so far, and how to go on from its last whole line.
#[derive(Clone)]
pub(super) struct Painted {
    parser: ParseState,
    stack: ScopeStack,
    /// The bytes and the UTF-16 units of the whole lines.
    done: (usize, usize),
    pieces: Vec<Piece>,
}

impl Painted {
    pub(super) fn new(syntax: &'static SyntaxReference) -> Self {
        Self {
            parser: ParseState::new(syntax),
            stack: ScopeStack::new(),
            done: (0, 0),
            pieces: Vec::new(),
        }
    }

    /// Paints `text`, which begins with all that was painted before, and gives its pieces.
    /// A last line without an end is painted, and read again the next time. `None` if the
    /// grammar fails on it.
    pub(super) fn go_on(&mut self, text: &str) -> Option<Vec<Piece>> {
        let mut last = Vec::new();
        for line in text.get(self.done.0..)?.split_inclusive('\n') {
            if line.ends_with('\n') {
                let units = paint(
                    &mut self.parser,
                    &mut self.stack,
                    line,
                    self.done.1,
                    &mut self.pieces,
                )?;
                self.done = (self.done.0 + line.len(), self.done.1 + units);
            } else {
                let (mut parser, mut stack) = (self.parser.clone(), self.stack.clone());
                paint(&mut parser, &mut stack, line, self.done.1, &mut last)?;
            }
        }
        let mut all = self.pieces.clone();
        all.extend(last);
        Some(all)
    }
}

/// Paints one line that begins at `from`, and says how long it is.
fn paint(
    parser: &mut ParseState,
    stack: &mut ScopeStack,
    line: &str,
    from: usize,
    pieces: &mut Vec<Piece>,
) -> Option<usize> {
    let changes = parser.parse_line(line, &SYNTAXES).ok()?;
    let (mut at, mut unit) = (0, from);
    let mut put = |stack: &ScopeStack, to: usize| -> Option<()> {
        let text = line.get(at..to)?;
        let end = unit + text.encode_utf16().count();
        if stack
            .as_slice()
            .first()
            .is_some_and(|it| NAMED.contains(it))
            && kind(stack, text.trim()).is_none()
        {
            names(text, line.get(to..).unwrap_or_default(), unit, pieces);
        } else if let Some(kind) = kind(stack, text.trim()).filter(|_| !text.trim().is_empty()) {
            match pieces.last_mut() {
                Some(last) if last.1 == unit && last.2 == kind => last.1 = end,
                _ => pieces.push((unit, end, kind)),
            }
        }
        (at, unit) = (to, end);
        Some(())
    };
    for (to, change) in &changes {
        put(stack, *to)?;
        stack.apply(change).ok()?;
    }
    put(stack, line.len())?;
    Some(unit - from)
}

/// The name of a value in JSON, which is a string as well.
static KEY: LazyLock<Scope> =
    LazyLock::new(|| Scope::new("meta.mapping.key.json").unwrap_or_default());

/// Words that begin something, which some grammars take for the type that can stand there.
const BEGINS: [&str; 9] = [
    "let", "const", "static", "var", "def", "fn", "type", "function", "auto",
];

/// The languages whose grammars leave names in expressions without a word on them, and in
/// which a name with a capital is a type.
static NAMED: LazyLock<Vec<Scope>> = LazyLock::new(|| {
    let named = [
        "source.rust",
        "source.js",
        "source.ts",
        "source.tsx",
        "source.python",
        "source.java",
        "source.kotlin",
        "source.swift",
        "source.cs",
        "source.go",
    ];
    named.iter().filter_map(|it| Scope::new(it).ok()).collect()
});

/// Words of today's Rust that its grammar does not know.
const NEWER: [&str; 4] = ["async", "await", "dyn", "try"];

/// Names in a piece that the grammar says nothing of: a type has a capital and small
/// letters, and what is called has `(` or `::<` behind it.
fn names(text: &str, rest: &str, from: usize, pieces: &mut Vec<Piece>) {
    let numbered = |kind: &str| {
        KINDS
            .iter()
            .position(|it| *it == kind)
            .and_then(|it| u8::try_from(it).ok())
    };
    let part = |it: char| it.is_alphanumeric() || it == '_';
    let (mut at, mut unit) = (0, from);
    while let Some(left) = text.get(at..).filter(|it| !it.is_empty()) {
        let inside = left.starts_with(part);
        let end = left.find(|it| part(it) != inside).unwrap_or(left.len());
        let word = left.get(..end).unwrap_or_default();
        let units = word.encode_utf16().count();
        let after = left.get(end..).filter(|it| !it.is_empty()).unwrap_or(rest);
        let kind = if !inside || word.starts_with(|it: char| it.is_ascii_digit()) {
            None
        } else if NEWER.contains(&word) {
            numbered("keyword")
        } else if word.starts_with(char::is_uppercase) && word.contains(char::is_lowercase) {
            numbered("type")
        } else if after.starts_with('(') || after.starts_with("::<") {
            numbered("function")
        } else {
            None
        };
        pieces.extend(kind.map(|kind| (unit, unit + units, kind)));
        (at, unit) = (at + end, unit + units);
    }
}

/// Texts painted lately, the newest last, so that one that streams is gone on with.
pub(super) struct Painter(Vec<(String, String, Painted)>);

/// How many of them are kept.
const KEPT: usize = 8;
/// More than this is not painted: nobody reads it, and it would take a second.
pub(super) const LONGEST: usize = 512 * 1024;

impl Painter {
    pub(super) const fn new() -> Self {
        Self(Vec::new())
    }

    /// The pieces of `text` in the language or file `named`; none when that is unknown.
    pub(super) fn paint(&mut self, named: &str, text: &str) -> Vec<Piece> {
        let Some(syntax) = grammar(named).filter(|_| text.len() <= LONGEST) else {
            return Vec::new();
        };
        let goes_on = |(of, old, painted): &(String, String, Painted)| {
            of == named
                && old
                    .get(..painted.done.0)
                    .is_some_and(|done| text.starts_with(done))
        };
        let found = self.0.iter().enumerate().filter(|(_, it)| goes_on(it));
        let found = found.max_by_key(|(_, it)| it.2.done.0).map(|(at, _)| at);
        let mut painted = found.map_or_else(|| Painted::new(syntax), |at| self.0.remove(at).2);
        let Some(pieces) = painted.go_on(text) else {
            return Vec::new();
        };
        self.0.drain(..(self.0.len() + 1).saturating_sub(KEPT));
        self.0.push((named.to_owned(), text.to_owned(), painted));
        pieces
    }
}

/// What the innermost scope that says anything says of `word`.
fn kind(stack: &ScopeStack, word: &str) -> Option<u8> {
    let numbered = |kind: &str| KINDS.iter().position(|it| *it == kind)?.try_into().ok();
    for scope in stack.as_slice().iter().rev() {
        if let Some((_, kind)) = RULES.iter().find(|(begins, _)| begins.is_prefix_of(*scope)) {
            return match KINDS.get(usize::from(*kind)) {
                Some(&"string") if stack.as_slice().contains(&KEY) => numbered("property"),
                Some(&"type") if BEGINS.contains(&word) => numbered("keyword"),
                Some(&"operator") if word.starts_with(char::is_alphabetic) => numbered("keyword"),
                _ => Some(*kind),
            };
        }
        if INNER.iter().any(|it| it.is_prefix_of(*scope)) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests;
