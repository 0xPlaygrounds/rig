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
use std::ops::Range;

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
    if let Some(total) = printable_ascii_len(line) {
        return wrap_ascii(line, total, width, columns);
    }
    wrap_unicode(line, width, columns)
}

/// Total byte length when every span contains only printable ASCII (`0x20..=0x7e`),
/// so every byte is a single width-1 grapheme with no tabs or control characters.
fn printable_ascii_len(line: &Line<'_>) -> Option<usize> {
    let mut total = 0;
    for span in &line.spans {
        if !span.content.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
            return None;
        }
        total += span.content.len();
    }
    Some(total)
}

/// Fast path for printable-ASCII lines: avoids `grapheme_indices` and per-character
/// `(&str, Style)` cell vectors while producing the exact same rows, styles, and
/// `RowWrap` metadata as [`wrap_unicode`].
fn wrap_ascii(
    line: &Line<'_>,
    total: usize,
    width: usize,
    columns: bool,
) -> Vec<(Line<'static>, Option<RowWrap>)> {
    if total <= width {
        return vec![(merge_ascii_all(line), None)];
    }
    let text: Cow<'_, str> = match line.spans.as_slice() {
        [only] => Cow::Borrowed(only.content.as_ref()),
        spans => {
            let mut buf = String::with_capacity(total);
            for span in spans {
                buf.push_str(span.content.as_ref());
            }
            Cow::Owned(buf)
        }
    };
    let bytes = text.as_bytes();
    let indent = hanging_indent_ascii(bytes, columns).min(width / 2);
    let mut rows = Vec::with_capacity((total / width.saturating_sub(indent).max(1)) + 2);
    let mut span_cursor = AsciiSpanCursor::new(line);
    let mut row_indent: usize = 0;
    let mut row_start: usize = 0;
    let mut row_end: usize = 0;
    let mut joint: Option<RowWrap> = None;

    let mut pos = 0;
    while pos < bytes.len() {
        let word_start = pos;
        while pos < bytes.len() && bytes.get(pos) != Some(&b' ') {
            pos += 1;
        }
        let blank = pos == word_start;
        while pos < bytes.len() && bytes.get(pos) == Some(&b' ') {
            pos += 1;
        }
        let word_end = pos;
        let word_width = word_end - word_start;
        let row_width = row_indent + (row_end - row_start);
        if row_width + word_width > width && row_width > indent {
            let mut trim_end = row_end;
            while trim_end > row_start && bytes.get(trim_end - 1) == Some(&b' ') {
                trim_end -= 1;
            }
            let emitted = span_cursor.emit_row(line, row_indent, row_start..trim_end);
            rows.push((emitted, joint.take()));
            let gap_end = if blank { word_end } else { row_end };
            let gap = text.get(trim_end..gap_end).unwrap_or_default().to_owned();
            joint = Some(RowWrap { gap, indent });
            row_indent = indent;
            row_start = if blank { word_end } else { word_start };
            row_end = row_start;
            if blank {
                continue;
            }
        }
        let mut cur = word_start;
        while cur < word_end {
            let row_width = row_indent + (row_end - row_start);
            let start = if joint.is_some() { indent } else { 0 };
            if row_width + 1 > width && row_width > start {
                let emitted = span_cursor.emit_row(line, row_indent, row_start..row_end);
                rows.push((emitted, joint.take()));
                joint = Some(RowWrap {
                    gap: String::new(),
                    indent,
                });
                row_indent = indent;
                row_start = cur;
                row_end = cur;
            } else {
                let room = width.saturating_sub(row_width).max(1);
                let take = room.min(word_end - cur);
                row_end += take;
                cur += take;
            }
        }
    }
    if row_indent > 0 || row_end > row_start || rows.is_empty() {
        let emitted = span_cursor.emit_row(line, row_indent, row_start..row_end);
        rows.push((emitted, joint));
    }
    rows
}

fn hanging_indent_ascii(bytes: &[u8], columns: bool) -> usize {
    let spaces = bytes.iter().take_while(|&&b| b == b' ').count();
    let rest = bytes.get(spaces..).unwrap_or_default();
    let marker = match rest {
        [b'-' | b'*' | b'>', b' ', ..] => 2,
        _ => {
            let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
            if digits > 0 && matches!(rest.get(digits..digits + 2), Some([b'.' | b')', b' '])) {
                digits + 2
            } else if columns {
                let word = rest.iter().take_while(|&&b| b != b' ').count();
                let after = rest.get(word..).unwrap_or_default();
                let gap = after.iter().take_while(|&&b| b == b' ').count();
                if word > 0 && gap >= 2 && after.len() > gap {
                    word + gap
                } else {
                    0
                }
            } else {
                0
            }
        }
    };
    spaces + marker
}

/// Merges a non-wrapping printable-ASCII line's spans by effective style,
/// matching `join(&cells).style(line.style)`.
fn merge_ascii_all(line: &Line<'_>) -> Line<'static> {
    match line.spans.as_slice() {
        [] => Line::default().style(line.style),
        [only] => {
            if only.content.is_empty() {
                Line::default().style(line.style)
            } else {
                Line::from(vec![Span::styled(
                    only.content.as_ref().to_owned(),
                    line.style.patch(only.style),
                )])
                .style(line.style)
            }
        }
        spans => {
            let mut out: Vec<Span<'static>> = Vec::with_capacity(spans.len());
            for span in spans {
                if span.content.is_empty() {
                    continue;
                }
                let style = line.style.patch(span.style);
                if let Some(last) = out.last_mut()
                    && last.style == style
                {
                    last.content.to_mut().push_str(span.content.as_ref());
                } else {
                    out.push(Span::styled(span.content.as_ref().to_owned(), style));
                }
            }
            Line::from(out).style(line.style)
        }
    }
}

/// Monotonic cursor over `line.spans` byte offsets for emitting wrapped ASCII rows.
struct AsciiSpanCursor {
    index: usize,
    offset: usize,
}

impl AsciiSpanCursor {
    fn new(_line: &Line<'_>) -> Self {
        Self {
            index: 0,
            offset: 0,
        }
    }

    fn emit_row(&mut self, line: &Line<'_>, indent: usize, range: Range<usize>) -> Line<'static> {
        if let [only] = line.spans.as_slice() {
            let style = line.style.patch(only.style);
            let slice = only.content.get(range).unwrap_or_default();
            if indent == 0 {
                return if slice.is_empty() {
                    Line::default().style(line.style)
                } else {
                    Line::from(vec![Span::styled(slice.to_owned(), style)]).style(line.style)
                };
            }
            if slice.is_empty() {
                return Line::from(vec![Span::styled(spaces(indent), Style::default())])
                    .style(line.style);
            }
            if style == Style::default() {
                let mut text = String::with_capacity(indent + slice.len());
                text.push_str(spaces(indent).as_ref());
                text.push_str(slice);
                return Line::from(vec![Span::styled(text, Style::default())]).style(line.style);
            }
            return Line::from(vec![
                Span::styled(spaces(indent), Style::default()),
                Span::styled(slice.to_owned(), style),
            ])
            .style(line.style);
        }

        let mut spans: Vec<Span<'static>> = Vec::new();
        if indent > 0 {
            spans.push(Span::styled(spaces(indent), Style::default()));
        }
        let mut cur = range.start;
        while cur < range.end {
            while let Some(span) = line.spans.get(self.index)
                && self.offset + span.content.len() <= cur
            {
                self.offset += span.content.len();
                self.index += 1;
            }
            let Some(span) = line.spans.get(self.index) else {
                break;
            };
            let span_end = self.offset + span.content.len();
            let piece_end = span_end.min(range.end);
            let local_start = cur - self.offset;
            let local_end = piece_end - self.offset;
            if let Some(piece) = span.content.get(local_start..local_end)
                && !piece.is_empty()
            {
                let style = line.style.patch(span.style);
                if let Some(last) = spans.last_mut()
                    && last.style == style
                {
                    last.content.to_mut().push_str(piece);
                } else {
                    spans.push(Span::styled(piece.to_owned(), style));
                }
            }
            cur = piece_end;
        }
        Line::from(spans).style(line.style)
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
    // How the row being filled continues the one before it.
    let mut joint: Option<RowWrap> = None;
    let mut cell_offset = 0;
    for word in words(&cells) {
        let word_widths = widths
            .get(cell_offset..cell_offset + word.len())
            .unwrap_or_default();
        cell_offset += word.len();
        let word_width: usize = word_widths.iter().map(|&w| usize::from(w)).sum();
        let blank = word.iter().all(|(symbol, _)| symbol.trim().is_empty());
        if row_width + word_width > width && row_width > indent {
            // Spaces at a break are dropped rather than carried over, but
            // not the indent the row starts with.
            let kept = if joint.is_some() { indent } else { 0 };
            let mut trim = row.len();
            while trim > kept
                && row
                    .get(trim - 1)
                    .is_some_and(|(symbol, _)| symbol.trim().is_empty())
            {
                trim -= 1;
            }
            let gap_from_row = row.get(trim..).unwrap_or_default();
            let gap_cap: usize = gap_from_row.iter().map(|(s, _)| s.len()).sum::<usize>()
                + if blank {
                    word.iter().map(|(s, _)| s.len()).sum::<usize>()
                } else {
                    0
                };
            let mut gap = String::with_capacity(gap_cap);
            for (symbol, _) in gap_from_row {
                gap.push_str(symbol);
            }
            row.truncate(trim);
            rows.push((join(&row).style(line.style), joint.take()));
            row.clear();
            row.extend(std::iter::repeat_n((" ", Style::default()), indent));
            row_width = indent;
            if blank {
                for (symbol, _) in word {
                    gap.push_str(symbol);
                }
            }
            joint = Some(RowWrap { gap, indent });
            if blank {
                continue;
            }
        }
        for (&(symbol, style), &w) in word.iter().zip(word_widths) {
            let cell = usize::from(w);
            // A row breaks inside a word once it holds more than its indent,
            // which the first row does not have.
            let start = if joint.is_some() { indent } else { 0 };
            if row_width + cell > width && row_width > start {
                rows.push((join(&row).style(line.style), joint.take()));
                row.clear();
                row.extend(std::iter::repeat_n((" ", Style::default()), indent));
                row_width = indent;
                joint = Some(RowWrap {
                    gap: String::new(),
                    indent,
                });
            }
            row.push((symbol, style));
            row_width += cell;
        }
    }
    if !row.is_empty() || rows.is_empty() {
        rows.push((join(&row).style(line.style), joint));
    }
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
    let marker: usize = match rest {
        [(first, _), (" ", _), ..] if HANGING_MARKERS.contains(first) => first.width() + 1,
        _ => match numbered_marker(rest) {
            0 if columns => column(rest),
            marker => marker,
        },
    };
    spaces + marker
}

/// The width of a first word and the two or more spaces after it, when
/// text follows them, else 0.
fn column(cells: &[(&str, Style)]) -> usize {
    let word = cells
        .iter()
        .take_while(|(symbol, _)| *symbol != " ")
        .count();
    let rest = cells.get(word..).unwrap_or_default();
    let gap = rest.iter().take_while(|(symbol, _)| *symbol == " ").count();
    match word > 0 && gap >= 2 && rest.len() > gap {
        true => cells
            .get(..word + gap)
            .unwrap_or_default()
            .iter()
            .map(|(symbol, _)| symbol.width())
            .sum(),
        false => 0,
    }
}

/// The width of a leading `12. ` or `3) `, else 0.
fn numbered_marker(cells: &[(&str, Style)]) -> usize {
    let digits = cells
        .iter()
        .take_while(|(symbol, _)| symbol.len() == 1 && symbol.bytes().all(|b| b.is_ascii_digit()))
        .count();
    match cells.get(digits..digits + 2) {
        Some([(dot, _), (" ", _)]) if digits > 0 && (*dot == "." || *dot == ")") => digits + 2,
        _ => 0,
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
