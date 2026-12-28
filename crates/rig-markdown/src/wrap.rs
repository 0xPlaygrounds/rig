//! Word wrapping of styled lines to a width: at word boundaries, a list
//! item's continuation rows under its text.
//!
//! ```
//! use ratatui_core::text::Line;
//! use rig_markdown::wrap::wrap_all;
//!
//! let rows = wrap_all(&[Line::from("one two three")], 8);
//! assert_eq!(rows.len(), 2);
//! ```

use std::borrow::Cow;

use ratatui_core::style::Style;
use ratatui_core::text::{Line, Span};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Static pool of ASCII spaces for zero-allocation indentation spans.
const SPACES: &str = "                                                                ";

pub(crate) fn spaces(count: usize) -> Cow<'static, str> {
    match SPACES.get(..count) {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(" ".repeat(count)),
    }
}

/// Markers after which a wrapped line's continuation rows are indented, so
/// a list item or a tool result keeps its left edge.
const HANGING_MARKERS: [&str; 5] = ["•", "-", "*", "›", ">"];

/// How a wrapped row continues the row before it: the line is the row
/// before, then `gap`, then this row's text past its `indent`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowWrap {
    /// The blanks the wrap dropped at the break.
    pub gap: String,
    /// How many spaces the row starts with that the line does not have,
    /// such as those keeping a list item's wrapped text under its text.
    pub indent: usize,
}

/// `line` wrapped at word boundaries into rows at most `width` columns
/// wide, each with how it continues the row before it (`None` for the
/// first). A word wider than a row is broken. Continuation rows are
/// indented like the text after the line's leading spaces and list marker,
/// or after its first word when two or more spaces follow that, by at most
/// half the width.
/// Every row keeps the line's style, so a background fills each. Where it
/// breaks depends on its text alone, not on its styles, so a line of code
/// wraps the same plain as colored.
pub fn wrap(line: &Line<'_>, width: usize) -> Vec<(Line<'static>, Option<RowWrap>)> {
    wrap_hanging(line, width, true)
}

/// [`wrap`] for text a person types: a first word's column does not set
/// the indent, as two spaces after it are more likely a slip than a column.
pub fn wrap_typed(line: &Line<'_>, width: usize) -> Vec<(Line<'static>, Option<RowWrap>)> {
    wrap_hanging(line, width, false)
}

/// [`wrap`], with or without a first word's `columns` setting the indent.
fn wrap_hanging(
    line: &Line<'_>,
    width: usize,
    columns: bool,
) -> Vec<(Line<'static>, Option<RowWrap>)> {
    let width = width.max(1);
    let bytes: usize = line.spans.iter().map(|span| span.content.len()).sum();
    if bytes <= width
        && line
            .spans
            .iter()
            .all(|span| span.content.bytes().all(|b| (0x20..=0x7e).contains(&b)))
    {
        let mut spans = Vec::with_capacity(line.spans.len());
        for span in &line.spans {
            if !span.content.is_empty() {
                append(&mut spans, &span.content, line.style.patch(span.style));
            }
        }
        return vec![(Line::from(spans).style(line.style), None)];
    }
    wrap_unicode(line, width, columns)
}

/// Extend a run of like-styled text without splitting its span.
pub(crate) fn append(spans: &mut Vec<Span<'static>>, text: &str, style: Style) {
    if let Some(last) = spans.last_mut()
        && last.style == style
    {
        last.content.to_mut().push_str(text);
    } else {
        spans.push(Span::styled(text.to_owned(), style));
    }
}

fn wrap_unicode(
    line: &Line<'_>,
    width: usize,
    columns: bool,
) -> Vec<(Line<'static>, Option<RowWrap>)> {
    let text_cap: usize = line.spans.iter().map(|span| span.content.len()).sum();
    let mut text = String::with_capacity(text_cap);
    for span in &line.spans {
        text.push_str(span.content.as_ref());
    }
    let cells = cells(line, &text);
    let widths: Vec<u8> = cells
        .iter()
        .map(|(symbol, _)| symbol.width() as u8)
        .collect();
    let total: usize = widths.iter().map(|&w| usize::from(w)).sum();
    if total <= width {
        return vec![(join(&cells).style(line.style), None)];
    }
    let indent = hanging_indent(&cells, columns).min(width / 2);
    let mut rows = Vec::new();
    let mut row: Vec<(&str, Style)> = Vec::with_capacity(width);
    let mut row_width = 0;
    let mut joint = None;
    let mut remaining = widths.as_slice();
    for word in words(&cells) {
        let (word_widths, rest) = remaining.split_at(word.len());
        remaining = rest;
        let word_width: usize = word_widths.iter().map(|&w| usize::from(w)).sum();
        // Only the first chunk can be all spaces. Every later chunk
        // starts with a nonblank, so the gap is entirely on the old row.
        let break_before = row_width > indent && row_width + word_width > width;
        for (at, (&cell, &w)) in word.iter().zip(word_widths).enumerate() {
            let start = if joint.is_some() { indent } else { 0 };
            let between_words = at == 0 && break_before;
            let w = usize::from(w);
            if between_words || (row_width > start && row_width + w > width) {
                let gap = if between_words {
                    let trailing = row
                        .iter()
                        .skip(start)
                        .rev()
                        .take_while(|(s, _)| s.trim().is_empty())
                        .count();
                    row.drain(row.len() - trailing..).map(|(s, _)| s).collect()
                } else {
                    String::new()
                };
                rows.push((join(&row).style(line.style), joint));
                joint = Some(RowWrap { gap, indent });
                row.clear();
                row.extend(std::iter::repeat_n((" ", Style::default()), indent));
                row_width = indent;
            }
            row.push(cell);
            row_width += w;
        }
    }
    rows.push((join(&row).style(line.style), joint));
    rows
}

/// Every line of `lines` wrapped to `width`.
pub fn wrap_all(lines: &[Line<'_>], width: usize) -> Vec<Line<'static>> {
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        out.extend(wrap(line, width).into_iter().map(|(row, _)| row));
    }
    out
}

/// The graphemes of `text`, `line`'s text, each in the style of the span
/// its first byte is in, over the line's: found in the whole text, so a
/// grapheme whose spans split it is one cell. A tab is four spaces, as
/// [`crate::code::untabbed`] draws code; other graphemes with a control
/// character are left out, as ratatui draws a line.
fn cells<'a>(line: &Line<'_>, text: &'a str) -> Vec<(&'a str, Style)> {
    let mut spans = line.spans.iter().scan(0, |end, span| {
        *end += span.content.len();
        Some((*end, line.style.patch(span.style)))
    });
    let mut span = spans.next();
    let mut out = Vec::with_capacity(text.len());
    for (at, grapheme) in text.grapheme_indices(true) {
        while let Some((end, _)) = span
            && end <= at
        {
            span = spans.next();
        }
        let style = span.map_or(line.style, |(_, style)| style);
        match grapheme {
            "\t" => out.extend(std::iter::repeat_n((" ", style), 4)),
            _ if grapheme.contains(char::is_control) => {}
            _ => out.push((grapheme, style)),
        }
    }
    out
}

/// The cells split into words, each with the spaces that follow it.
fn words<'a, 'b>(cells: &'b [(&'a str, Style)]) -> impl Iterator<Item = &'b [(&'a str, Style)]> {
    let space = |symbol: &str| symbol.trim().is_empty();
    cells.chunk_by(move |(before, _), (after, _)| !space(before) || space(after))
}

/// The width of the leading spaces, plus a list marker and its space, or
/// else, with `columns`, a first word and the two or more spaces after it
/// that start a column, such as a line number's or a command's.
fn hanging_indent(cells: &[(&str, Style)], columns: bool) -> usize {
    let spaces = cells
        .iter()
        .take_while(|(symbol, _)| *symbol == " ")
        .count();
    let rest = cells.get(spaces..).unwrap_or_default();
    let Some(end) = rest.iter().position(|(symbol, _)| *symbol == " ") else {
        return spaces;
    };
    let (word, after) = rest.split_at(end);
    match word {
        [(marker, _)] if HANGING_MARKERS.contains(marker) => spaces + marker.width() + 1,
        [digits @ .., ("." | ")", _)]
            if !digits.is_empty()
                && digits
                    .iter()
                    .all(|(symbol, _)| matches!(symbol.as_bytes(), [b'0'..=b'9'])) =>
        {
            spaces + end + 1
        }
        _ if columns => {
            let gap = after
                .iter()
                .take_while(|(symbol, _)| *symbol == " ")
                .count();
            if gap >= 2 && gap < after.len() {
                spaces + gap + word.iter().map(|(symbol, _)| symbol.width()).sum::<usize>()
            } else {
                spaces
            }
        }
        _ => spaces,
    }
}

/// One row from its cells, neighbouring cells of one style in one span.
fn join(cells: &[(&str, Style)]) -> Line<'static> {
    let spans: Vec<Span<'static>> = cells
        .chunk_by(|(_, before), (_, after)| before == after)
        .map(|run| {
            let style = run.first().map(|(_, style)| *style).unwrap_or_default();
            let cap: usize = run.iter().map(|(symbol, _)| symbol.len()).sum();
            let mut text = String::with_capacity(cap);
            for (symbol, _) in run {
                text.push_str(symbol);
            }
            Span::styled(text, style)
        })
        .collect();
    Line::from(spans)
}

#[cfg(test)]
mod tests;
