//! What of a Markdown answer is said aloud, a sentence at a time, while it
//! still streams.

use std::sync::LazyLock;

use regex::Regex;

/// Markdown and what is said in its place, in this order.
static MARKUP: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
    let markup = [
        // The marks of headings, quotes and list items.
        (r"^(?:(?:#{1,6}|>|[-*+]|\d{1,3}[.)])\s+)+", ""),
        // Links and images: their text.
        (r"!?\[([^\]]*)\]\([^)]*\)", "$1"),
        (r"<?https?://\S*[^\s.,;:!?)>]>?", ""),
        (r"~~|`", ""),
    ];
    let compiled = markup.map(|(mark, said)| Some((Regex::new(mark).ok()?, said)));
    compiled.into_iter().flatten().collect()
});

/// How many letters an opening has at least: less is no faster to make.
const OPENING: usize = 12;
/// How many letters come after a word of [`JOINS`], for a sentence without a comma to be
/// worth breaking before it.
const REST: usize = 24;
/// Words that one takes breath before.
const JOINS: [&str; 10] = [
    "and", "but", "or", "so", "because", "which", "while", "when", "if", "where",
];

/// The sentences to say of `text`, which grows until it is `done`. Code
/// blocks and tables are left out. More text only adds sentences after these,
/// so a caller says those past the ones it said before.
pub(crate) fn sentences(text: &str, done: bool) -> Vec<String> {
    let mut said = Vec::new();
    let mut fence = None::<&str>;
    for line in text.split_inclusive('\n') {
        let whole = done || line.ends_with('\n');
        let line = line.trim();
        let ticks = line.len() - line.trim_start_matches(['`', '~']).len();
        let mark = line.get(..ticks).filter(|mark| mark.len() >= 3);
        if let Some(open) = fence {
            if mark.is_some_and(|mark| mark == line && mark.starts_with(open)) {
                fence = None;
            }
        } else if mark.is_some() {
            fence = mark;
        } else if !line.starts_with('|') {
            cut(&plain(line, whole), whole, &mut said);
        }
    }
    said
}

/// The first part of the first sentence of `text`, up to a comma or a word such as "and", so
/// that the voice can begin before all of a long one is made. None where that sentence is
/// short, has no such place or is over before it. More text never changes it.
pub(crate) fn opening(text: &str) -> Option<String> {
    let line = text.lines().map(str::trim).find(|line| !line.is_empty())?;
    if ["|", "```", "~~~"]
        .iter()
        .any(|mark| line.starts_with(mark))
    {
        return None;
    }
    let plain = plain(line, false);
    let plain = plain.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = plain.char_indices().enumerate().peekable();
    while let Some((count, (at, c))) = chars.next() {
        let spaced = chars.peek().is_some_and(|(_, (_, next))| *next == ' ');
        match c {
            '.' | '!' | '?' | '…' if spaced => return None,
            ',' | ';' | ':' | '—' | '–' if spaced && count >= OPENING => {
                return plain.get(..at + c.len_utf8()).map(str::to_owned);
            }
            ' ' if count >= OPENING => {
                let rest = plain.get(at + 1..)?;
                let word = rest.split_once(' ').map(|(word, _)| word);
                if word.is_some_and(|word| JOINS.contains(&word)) {
                    let next = || rest.chars().take(REST);
                    let ends = next().any(|c| matches!(c, '.' | '!' | '?' | '…'));
                    let worth = !ends && next().count() == REST;
                    return plain.get(..at).filter(|_| worth).map(str::to_owned);
                }
            }
            _ => {}
        }
    }
    None
}

/// `line` without its Markdown. One not yet `whole` ends before a link that
/// may still be coming.
fn plain(line: &str, whole: bool) -> String {
    let mut line = line.to_owned();
    for (mark, said) in MARKUP.iter() {
        line = mark.replace_all(&line, *said).into_owned();
    }
    if let Some(link) = line.find('[').filter(|_| !whole) {
        line.truncate(link);
    }
    let mut plain = String::with_capacity(line.len());
    let (mut before, mut chars) = (' ', line.chars().peekable());
    while let Some(c) = chars.next() {
        let after = chars.peek().copied().unwrap_or(' ');
        let both = |is: fn(char) -> bool| is(before) && is(after);
        match c {
            '_' => plain.push(' '),
            // Emphasis, unless it multiplies.
            '*' if !both(char::is_alphanumeric) && !both(char::is_whitespace) => {}
            c => plain.push(c),
        }
        before = c;
    }
    plain
}

/// Adds the sentences of `line` to `said`: up to its last full one, or all
/// of it when it is `whole`. A lowercase word goes on with the sentence, as
/// after "e.g.".
fn cut(line: &str, whole: bool, said: &mut Vec<String>) {
    let mut say = |from: usize, to: usize| {
        let words: Vec<_> = line
            .get(from..to)
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        let words = words.join(" ");
        if words.contains(char::is_alphanumeric) {
            said.push(words);
        }
    };
    // Whether a sentence just ended, and whether a space followed.
    let (mut start, mut ended, mut spaced) = (0, false, false);
    for (at, c) in line.char_indices() {
        match c {
            '.' | '!' | '?' | '…' => (ended, spaced) = (true, false),
            '。' | '！' | '？' => {
                let end = at + c.len_utf8();
                say(start, end);
                (start, ended, spaced) = (end, false, false);
            }
            '"' | '\'' | '”' | '’' | ')' | ']' if ended && !spaced => {}
            c if c.is_whitespace() => spaced = ended,
            c => {
                if spaced && !c.is_lowercase() {
                    say(start, at);
                    start = at;
                }
                (ended, spaced) = (false, false);
            }
        }
    }
    if whole {
        say(start, line.len());
    }
}

#[cfg(test)]
mod tests;
