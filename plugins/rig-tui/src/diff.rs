//! A unified diff a tool returned, drawn in the transcript: each line
//! with its numbers in the old and the new file, in the colors of the
//! file's language once drawn ([`Code`]), removed lines on red
//! and added ones on green ([`Theme`]), and the words a changed line
//! changed on a stronger shade of each.

use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use rig_core::tool::FileChange;
use rig_markdown::code::untabbed;
use similar::{ChangeTag, TextDiff};

use crate::highlight::{Code, Language};
use crate::renderers::CodeLine;
use crate::{LookLine, Theme};

/// What a line of the diff is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Text around the diff, such as a tool's summary.
    Other,
    /// A `---` or `+++` line naming a file.
    File,
    /// A hunk's `@@` header.
    Hunk,
    /// A line the same in both files, with its numbers in each.
    Same(usize, usize),
    /// A removed line, with its number in the old file.
    Removed(usize),
    /// An added line, with its number in the new file.
    Added(usize),
}

/// `text` drawn as a unified diff when it holds a hunk header, else
/// `None`, in `theme`'s colors.
pub fn unified_lines(text: &str, theme: &Theme) -> Option<Vec<LookLine>> {
    if !text.lines().any(|line| header(line).is_some()) {
        return None;
    }
    Some(draw(classify(text), None, theme))
}

/// `change`'s hunks drawn as [`unified_lines`] draws them, in the colors
/// of its path's language, without the `---`/`+++` lines naming its file.
pub fn change_lines(change: &FileChange, theme: &Theme) -> Vec<LookLine> {
    let mut lines = classify(&change.unified());
    lines.retain(|(kind, _)| *kind != Kind::File);
    draw(lines, Some(change.path.as_str()), theme)
}

/// The classified `lines` of a diff of the file at `path`, each drawn.
fn draw(lines: Vec<(Kind, String)>, path: Option<&str>, theme: &Theme) -> Vec<LookLine> {
    let width = lines
        .iter()
        .map(|(kind, _)| match kind {
            Kind::Same(old, new) => (*old).max(*new),
            Kind::Removed(at) | Kind::Added(at) => *at,
            Kind::Other | Kind::File | Kind::Hunk => 0,
        })
        .max()
        .unwrap_or_default()
        .to_string()
        .len();
    let mut drawn: Vec<_> = lines
        .iter()
        .map(|(kind, text)| {
            let number = |at: Option<usize>| {
                at.map_or_else(|| " ".repeat(width), |at| format!("{at:>width$}"))
            };
            let gutter =
                |old, new, sign| Span::from(format!("    {} {} {sign} ", number(old), number(new)));
            let line = match *kind {
                Kind::Other | Kind::Hunk => Line::from(format!("    {text}")).dim(),
                Kind::File => Line::from(format!("    {text}")).bold(),
                Kind::Same(old, new) => Line::from(gutter(Some(old), Some(new), ' ').dim()),
                Kind::Removed(n) => Line::from(gutter(Some(n), None, '-').red()).bg(theme.removed),
                Kind::Added(n) => Line::from(gutter(None, Some(n), '+').green()).bg(theme.added),
            };
            LookLine::from(line)
        })
        .collect();
    let path = path.or_else(|| {
        let files = lines.iter().filter(|(kind, _)| *kind == Kind::File);
        let mut paths = files.filter_map(|(_, line)| line.get(4..)).map(str::trim);
        paths.rfind(|path| *path != "/dev/null")
    });
    if let Some(path) = path {
        highlight(&lines, path, &mut drawn);
    }
    // A run of removals pairs in order with the additions immediately after it.
    let mut removed = 0..0;
    for (at, (kind, text)) in lines.iter().enumerate() {
        match kind {
            Kind::Removed(_) => {
                if removed.end != at {
                    removed.start = at;
                }
                removed.end = at + 1;
            }
            Kind::Added(_) => {
                if let Some(old) = removed.next() {
                    let (before, after) = drawn.split_at_mut(at);
                    if let (Some((_, was)), Some(left), Some(right)) =
                        (lines.get(old), before.get_mut(old), after.first_mut())
                    {
                        changed_words((was, text), (&mut left.line, &mut right.line), theme);
                    }
                }
            }
            _ => removed = 0..0,
        }
    }
    for ((kind, text), look) in lines.into_iter().zip(&mut drawn) {
        let plain = match kind {
            Kind::Same(..) => true,
            Kind::Added(_) | Kind::Removed(_) => look.line.spans.len() == 1 && !text.is_empty(),
            _ => false,
        };
        if plain {
            look.line.push_span(Span::from(text));
        }
    }
    drawn
}

/// Each line of the diff `text` with what it is, tabs made spaces and
/// the sign of a hunk's line taken off. A hunk holds only the lines that
/// [`fits`] it, so a removed line starting with `--` is not taken for a
/// file. It ends early at a line that doesn't fit, as after output cut off
/// by `head`, and that line is read as one outside any hunk.
fn classify(text: &str) -> Vec<(Kind, String)> {
    let (mut old, mut new) = (0, 0);
    let (mut old_left, mut new_left) = (0usize, 0usize);
    let step = |at: &mut usize| std::mem::replace(at, at.saturating_add(1));
    let raws: Vec<&str> = text.lines().collect();
    let mut in_blanks = false;
    let lines = raws.iter().enumerate().map(|(at, raw)| {
        let rest = raws.get(at + 1..).unwrap_or_default();
        // A blank line after one that fit fits while both sides have lines
        // left: [`fits`] looked past the whole run at its first.
        let fit = if in_blanks && raw.is_empty() {
            old_left > 0 && new_left > 0
        } else {
            fits(raw, rest, old_left, new_left)
        };
        in_blanks = fit && raw.is_empty();
        if !fit {
            (old_left, new_left) = (0, 0);
            let line = untabbed(raw);
            return match header(&line) {
                Some(((old_start, old_count), (new_start, new_count))) => {
                    (old, new) = (old_start, new_start);
                    (old_left, new_left) = (old_count, new_count);
                    (Kind::Hunk, line)
                }
                None if line.starts_with("--- ") || line.starts_with("+++ ") => (Kind::File, line),
                None => (Kind::Other, line),
            };
        }
        let kind = match raw.chars().next() {
            Some('-') => {
                old_left -= 1;
                Kind::Removed(step(&mut old))
            }
            Some('+') => {
                new_left -= 1;
                Kind::Added(step(&mut new))
            }
            Some(' ') | None => {
                (old_left, new_left) = (old_left - 1, new_left - 1);
                Kind::Same(step(&mut old), step(&mut new))
            }
            _ => return (Kind::Other, untabbed(raw)),
        };
        (kind, untabbed(raw.get(1..).unwrap_or_default()))
    });
    lines.collect()
}

/// Whether the line `raw`, with the lines `rest` after it, belongs to a
/// hunk with `old` and `new` lines left: its sign fits what is left. A
/// blank line is an empty context line, as `diff.suppressBlankEmpty`
/// writes one, only when its hunk ends with it or the blank lines after it,
/// or the next line that isn't blank fits what is left, so a blank line
/// after a hunk cut short is not.
fn fits(raw: &str, rest: &[&str], old: usize, new: usize) -> bool {
    match raw.chars().next() {
        Some('-') => old > 0,
        Some('+') => new > 0,
        Some(' ') => old > 0 && new > 0,
        None if old > 0 && new > 0 => {
            let blanks = rest.iter().take_while(|line| line.is_empty()).count();
            let taken = blanks.min(old - 1).min(new - 1);
            let (old, new) = (old - 1 - taken, new - 1 - taken);
            let next = rest.get(blanks).filter(|_| taken == blanks);
            old == 0 && new == 0 || next.is_some_and(|next| fits(next, &[], old, new))
        }
        // `\ No newline at end of file` can come between a hunk's removed
        // and added lines.
        _ => raw.starts_with("\\ ") && (old > 0 || new > 0),
    }
}

/// A hunk header's start and count in the old file and in the new, as in
/// `@@ -12,3 +12,4 @@`; a count left out is 1.
fn header(line: &str) -> Option<((usize, usize), (usize, usize))> {
    let rest = line.strip_prefix("@@ -")?;
    let (ranges, _) = rest.split_once(" @@")?;
    let (old, new) = ranges.split_once(" +")?;
    let range = |range: &str| -> Option<(usize, usize)> {
        match range.split_once(',') {
            Some((start, count)) => Some((start.parse().ok()?, count.parse().ok()?)),
            None => Some((range.parse().ok()?, 1)),
        }
    };
    Some((range(old)?, range(new)?))
}

/// Give each gutter its code in the hunk's old or new file. Unchanged
/// lines contribute to both grammars but keep the old side's colors.
fn highlight(lines: &[(Kind, String)], path: &str, mut drawn: &mut [LookLine]) {
    for hunk in lines.chunk_by(|_, (kind, _)| *kind != Kind::Hunk) {
        let (rows, rest) = drawn.split_at_mut(hunk.len());
        drawn = rest;
        for old in [true, false] {
            let side = hunk.iter().enumerate().filter(|(_, (kind, _))| match kind {
                Kind::Same(..) => true,
                Kind::Removed(_) => old,
                Kind::Added(_) => !old,
                _ => false,
            });
            let text: Vec<_> = side.clone().map(|(_, (_, text))| text.as_str()).collect();
            if text.is_empty() {
                continue;
            }
            let code = Code::new(&text.join("\n"), Language::File(path));
            if !code.has_grammar() {
                return;
            }
            for (index, (at, _)) in side.enumerate() {
                if let Some(row) = rows.get_mut(at)
                    && row.code.is_none()
                {
                    row.code = Some(CodeLine {
                        code: code.clone(),
                        index,
                        at: row.line.spans.iter().map(|span| span.content.len()).sum(),
                    });
                }
            }
        }
    }
}

/// Append the words of a paired removal and addition directly after their
/// gutters. Leave pairs with too little in common for the plain fallback.
fn changed_words(
    (before, after): (&str, &str),
    (old, new): (&mut Line<'static>, &mut Line<'static>),
    theme: &Theme,
) {
    let diff = TextDiff::from_words(before, after);
    if diff.ratio() < 0.3 {
        return;
    }
    let mut was = String::new();
    let mut is = String::new();
    let flush = |line: &mut Line<'static>, plain: &mut String| {
        if !plain.is_empty() {
            line.push_span(Span::from(std::mem::take(plain)));
        }
    };
    for change in diff.iter_all_changes() {
        let word = change.value();
        let (line, plain, tint) = match change.tag() {
            ChangeTag::Equal => {
                was.push_str(word);
                is.push_str(word);
                continue;
            }
            ChangeTag::Delete => (&mut *old, &mut was, theme.removed_word),
            ChangeTag::Insert => (&mut *new, &mut is, theme.added_word),
        };
        flush(line, plain);
        line.push_span(Span::styled(word.to_owned(), theme.changed_word(tint)));
    }
    flush(old, &mut was);
    flush(new, &mut is);
}

#[cfg(test)]
mod tests;
