//! A markdown table laid out to a width: its columns at their widest cell
//! when they fit, else shrunk fairly with each cell wrapped in its column,
//! and when even that leaves a column too narrow to read, each row as a
//! record of `header  value` lines.

use ratatui_core::style::{Modifier, Stylize};
use ratatui_core::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use crate::code::untabbed;
use crate::wrap::wrap;

/// A cell: its lines (a `<br>` starts another), each its spans.
#[derive(Default)]
pub(super) struct Cell {
    pub(super) lines: Vec<Vec<Span<'static>>>,
}

/// A table being written: its rows of cells, the header's first.
#[derive(Default)]
pub(super) struct Table {
    pub(super) rows: Vec<Vec<Cell>>,
    pub(super) header_rows: usize,
}

/// Between two columns.
const GAP: &str = "   ";

/// A column is not made narrower than its longest word, up to this, nor
/// than this many cells, unless its widest cell is.
const LONGEST_WORD: usize = 30;
const NARROWEST: usize = 6;

/// `table`'s lines at `width` (any width with `None`), the first after
/// `first` and the others after `rest`, the indents of the block it is in.
pub(super) fn lines(
    table: Table,
    (first, rest): (Vec<Span<'static>>, Vec<Span<'static>>),
    width: Option<usize>,
) -> Vec<Line<'static>> {
    let Table { rows, header_rows } = table;
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let natural: Vec<usize> = (0..columns)
        .map(|at| column(&rows, at).map(cell_width).max().unwrap_or(0))
        .collect();
    let indent: usize = first.iter().map(Span::width).sum();
    let room = width.unwrap_or(usize::MAX).saturating_sub(indent);
    let gaps = GAP.len() * columns.saturating_sub(1);
    let mut prefixes = std::iter::once(first).chain(std::iter::repeat(rest));
    match fit(&rows, &natural, room.saturating_sub(gaps)) {
        Some(widths) => grid(rows, header_rows, &widths, &mut prefixes),
        // A header alone has no records: its cells at their own width.
        None if rows.len() <= header_rows => grid(rows, header_rows, &natural, &mut prefixes),
        None => records(rows, header_rows, room, &mut prefixes),
    }
}

/// The cells of column `at`, the header's too.
fn column(rows: &[Vec<Cell>], at: usize) -> impl Iterator<Item = &Cell> {
    rows.iter().filter_map(move |row| row.get(at))
}

/// The widest of `cell`'s lines, as drawn.
fn cell_width(cell: &Cell) -> usize {
    let width = |span: &Span<'static>| {
        let mut parts = span.content.split('\t');
        let first = parts.next().unwrap_or_default().width();
        parts.fold(first, |width, part| width + 4 + part.width())
    };
    let line = |spans: &Vec<Span<'static>>| spans.iter().map(width).sum();
    cell.lines.iter().map(line).max().unwrap_or(0)
}

/// The widest word of `cell`, at most [`LONGEST_WORD`].
fn longest_word(cell: &Cell) -> usize {
    let words = cell
        .lines
        .iter()
        .flatten()
        .flat_map(|span| span.content.split_whitespace());
    words.map(str::width).max().unwrap_or(0).min(LONGEST_WORD)
}

/// The columns' widths in `room` cells: their `natural` widths when those
/// fit, else each its least plus a share of the rest by how much more it
/// wants; `None` when the least do not fit.
fn fit(rows: &[Vec<Cell>], natural: &[usize], room: usize) -> Option<Vec<usize>> {
    let total = natural.iter().sum::<usize>();
    if total <= room {
        return Some(natural.to_vec());
    }
    let mut widths: Vec<usize> = natural
        .iter()
        .enumerate()
        .map(|(at, &wide)| {
            let word = column(rows, at).map(longest_word).max().unwrap_or(0);
            word.max(NARROWEST).min(wide)
        })
        .collect();
    let minimum = widths.iter().sum::<usize>();
    let spare = room.checked_sub(minimum)?;
    let wanted = total - minimum;
    for (width, &wide) in widths.iter_mut().zip(natural) {
        // The product can pass `usize` on 32 bits. Natural exceeds room,
        // and minimum fits in room, so the denominator is positive.
        *width += ((wide - *width) as u128 * spare as u128 / wanted as u128) as usize;
    }
    // What the shares rounded down, less than a cell each, goes a cell
    // apiece to the first columns still wanting.
    let left = room.saturating_sub(widths.iter().sum());
    let wanting = widths.iter_mut().zip(natural).filter(|(w, n)| **w < **n);
    wanting.take(left).for_each(|(width, _)| *width += 1);
    Some(widths)
}

/// `cell`'s lines wrapped to `width`.
fn wrapped(cell: Cell, width: usize) -> Vec<Line<'static>> {
    cell.lines
        .into_iter()
        .flat_map(|spans| wrap(&Line::from(spans), width))
        .map(|(row, _)| row)
        .collect()
}

/// The rows in columns of `widths`, the header's bold and underlined, a
/// blank line between the body's rows when any of them wrapped.
fn grid(
    rows: Vec<Vec<Cell>>,
    header_rows: usize,
    widths: &[usize],
    prefixes: &mut impl Iterator<Item = Vec<Span<'static>>>,
) -> Vec<Line<'static>> {
    let laid: Vec<Vec<_>> = rows
        .into_iter()
        .map(|mut row| {
            row.resize_with(widths.len(), Cell::default);
            row.into_iter()
                .zip(widths)
                .map(|(cell, &width)| wrapped(cell, width))
                .collect()
        })
        .collect();
    let tall = laid
        .iter()
        .skip(header_rows)
        .any(|row| row.iter().any(|cell| cell.len() > 1));
    let mut lines = Vec::new();
    for (index, mut row) in laid.into_iter().enumerate() {
        let header = index < header_rows;
        if tall && index > header_rows {
            lines.push(Line::default());
        }
        let height = row.iter().map(Vec::len).max().unwrap_or(0).max(1);
        for at in 0..height {
            let mut spans = prefixes.next().unwrap_or_default();
            for (column, (cell, width)) in row.iter_mut().zip(widths).enumerate() {
                if column > 0 {
                    spans.push(Span::from(GAP));
                }
                let line = cell.get_mut(at);
                let used = line.as_deref().map_or(0, Line::width);
                if let Some(line) = line {
                    if header {
                        for span in &mut line.spans {
                            span.style = span
                                .style
                                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
                        }
                    }
                    spans.append(&mut line.spans);
                }
                if column + 1 < widths.len() {
                    spans.push(Span::from(crate::wrap::spaces(width.saturating_sub(used))));
                }
            }
            lines.push(Line::from(spans));
        }
    }
    lines
}

/// The body's rows as records in `room` cells, a blank line between
/// them: each cell after its column's header in bold, or under it when
/// the two do not fit side by side.
fn records(
    rows: Vec<Vec<Cell>>,
    header_rows: usize,
    room: usize,
    prefixes: &mut impl Iterator<Item = Vec<Span<'static>>>,
) -> Vec<Line<'static>> {
    let labels: Vec<String> = rows
        .first()
        .filter(|_| header_rows > 0)
        .map(|header| {
            let text = |cell: &Cell| {
                let lines = cell.lines.iter().map(|spans| {
                    spans
                        .iter()
                        .map(|span| span.content.as_ref())
                        .collect::<String>()
                });
                untabbed(&lines.collect::<Vec<_>>().join(" "))
            };
            header.iter().map(text).collect()
        })
        .unwrap_or_default();
    let label_width = labels.iter().map(|label| label.width()).max().unwrap_or(0);
    let beside = label_width + 2 + 2 * NARROWEST <= room;
    let mut lines = Vec::new();
    for (index, row) in rows.into_iter().skip(header_rows).enumerate() {
        if index > 0 {
            lines.push(Line::default());
        }
        for (at, cell) in row.into_iter().enumerate() {
            let label = labels.get(at).cloned().unwrap_or_default();
            let mut spans = prefixes.next().unwrap_or_default();
            let indent = if beside { label_width + 2 } else { 2 };
            let mut value = wrapped(cell, room.saturating_sub(indent).max(1)).into_iter();
            let pad = indent.saturating_sub(label.width());
            spans.push(Span::from(label).bold());
            if beside {
                spans.push(Span::from(crate::wrap::spaces(pad)));
                if let Some(line) = value.next() {
                    spans.extend(line.spans);
                }
            }
            lines.push(Line::from(spans));
            for line in value {
                let mut spans = prefixes.next().unwrap_or_default();
                spans.push(Span::from(crate::wrap::spaces(indent)));
                spans.extend(line.spans);
                lines.push(Line::from(spans));
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests;
