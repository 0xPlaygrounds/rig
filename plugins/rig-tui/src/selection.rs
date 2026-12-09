//! Mouse click streaks and selection over logical transcript or painted rows.

use std::ops::Range;
use std::time::{Duration, Instant};

use bevy_ecs::prelude::{Entity, Resource};
use ratatui::buffer::{Buffer, Cell, CellWidth};
use ratatui::layout::{Position, Rect};
use ratatui::style::Modifier;
use unicode_segmentation::UnicodeSegmentation;

use super::pane::PaneState;
use super::view::{DrawnLine, join_rows, unwrapped_row};

pub(crate) const MULTI_CLICK_WINDOW: Duration = Duration::from_millis(450);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SelectUnit {
    #[default]
    Char,
    WordOrLink,
    Line,
    Block,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClickStreak {
    at: Position,
    when: Instant,
    count: u8,
}

impl ClickStreak {
    pub(crate) fn press(prev: Option<Self>, at: Position, now: Instant) -> Self {
        let count = prev
            .filter(|prev| {
                at.y == prev.at.y
                    && at.x.abs_diff(prev.at.x) <= 1
                    && now.saturating_duration_since(prev.when) <= MULTI_CLICK_WINDOW
            })
            .map_or(1, |prev| prev.count.saturating_add(1).min(4));
        Self {
            at,
            when: now,
            count,
        }
    }

    pub(crate) fn unit(self) -> SelectUnit {
        match self.count {
            1 => SelectUnit::Char,
            2 => SelectUnit::WordOrLink,
            3 => SelectUnit::Line,
            _ => SelectUnit::Block,
        }
    }
}

#[derive(Resource, Clone, Copy)]
pub(crate) struct ClickClock(pub(crate) fn() -> Instant);

impl Default for ClickClock {
    fn default() -> Self {
        Self(Instant::now)
    }
}

pub(crate) enum Selection {
    Dragging(Gesture),
    CopyPending(Gesture),
    Done(Resolved),
}

#[derive(Clone, Copy)]
pub(crate) struct Gesture {
    pub(crate) from: Position,
    pub(crate) to: Position,
    pub(crate) unit: SelectUnit,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurfaceId {
    Screen,
    Panel(Entity),
    Body,
    Picker(Entity),
    Completion,
}

/// Paint order, bottom to top. Index zero is the bare screen.
pub(crate) struct Surfaces(pub(crate) Vec<(SurfaceId, Rect)>);

impl Surfaces {
    fn owner(&self, at: Position) -> Option<usize> {
        self.0.iter().rposition(|(_, area)| area.contains(at))
    }

    pub(crate) fn panel_at(&self, at: Position) -> Option<Entity> {
        match self.0.get(self.owner(at)?)?.0 {
            SurfaceId::Panel(entity) => Some(entity),
            _ => None,
        }
    }

    fn covered(&self, owner: usize, rect: Rect) -> bool {
        self.0
            .iter()
            .skip(owner + 1)
            .any(|(_, area)| area.intersects(rect))
    }
}

struct CellRun {
    rect: Rect,
    symbol: String,
}

/// A release retains text and screen runs, never a query against future rows.
pub(crate) struct Resolved {
    pub(crate) text: String,
    surface: (SurfaceId, Rect),
    viewport: Option<(Rect, usize)>,
    runs: Vec<CellRun>,
}

fn viewport(pane: Option<&PaneState>) -> Option<(Rect, usize)> {
    pane.map(|pane| (pane.area, pane.on_screen.start))
}

impl Resolved {
    pub(crate) fn panel(&self) -> Option<Entity> {
        match self.surface.0 {
            SurfaceId::Panel(entity) => Some(entity),
            _ => None,
        }
    }

    pub(crate) fn mark(&self, buffer: &mut Buffer, surfaces: &Surfaces, pane: Option<&PaneState>) {
        let Some(owner) = surfaces
            .0
            .iter()
            .rposition(|surface| *surface == self.surface)
        else {
            return;
        };
        if self.viewport != viewport(pane) {
            return;
        }
        let visible = || {
            self.runs
                .iter()
                .filter(|run| !surfaces.covered(owner, run.rect))
        };
        if visible().all(|run| matches_cells(buffer, run.rect, &run.symbol)) {
            for run in visible() {
                buffer.set_style(run.rect, Modifier::REVERSED);
            }
        }
    }

    fn push(&mut self, rect: Rect, symbol: &str) {
        self.runs.push(CellRun {
            rect,
            symbol: symbol.to_owned(),
        });
    }
}

/// A half-open range in reading order, by logical line start and byte.
type Point = (usize, usize);

fn hull<T: Ord>(anchor: Range<T>, head: Range<T>) -> Range<T> {
    anchor.start.min(head.start)..anchor.end.max(head.end)
}

impl Gesture {
    pub(crate) fn resolve(
        self,
        buffer: &Buffer,
        surfaces: &Surfaces,
        pane: Option<&PaneState>,
    ) -> Option<Resolved> {
        if self.unit == SelectUnit::Char && self.from == self.to {
            return None;
        }
        let owner = surfaces.owner(self.from)?;
        let &surface @ (_, area) = surfaces.0.get(owner)?;
        let mut result = Resolved {
            text: String::new(),
            surface,
            viewport: viewport(pane),
            runs: Vec::new(),
        };
        let clamp = |at: Position, area: Rect| {
            Position::new(
                at.x.max(area.left()).min(area.right().saturating_sub(1)),
                at.y.max(area.top()).min(area.bottom().saturating_sub(1)),
            )
        };
        let head = clamp(self.to, area);
        let frame = Surface {
            buffer,
            surfaces,
            owner,
            area,
        };
        let transcript = pane.map(|pane| Transcript {
            pane,
            frame: &frame,
        });
        if let Some((transcript, anchor)) = transcript
            .as_ref()
            .and_then(|transcript| Some((transcript, transcript.hit(self.from)?)))
        {
            let anchor = transcript.unit(anchor, self.unit)?;
            let area = transcript.text_area();
            let mut to = clamp(head, area);
            if self.unit == SelectUnit::Char {
                if head.y < area.top() {
                    to.x = area.left();
                } else if head.y >= area.bottom() {
                    to.x = area.right().saturating_sub(1);
                }
            }
            let range = match transcript
                .hit(to)
                .and_then(|hit| transcript.unit(hit, self.unit))
            {
                Some(head) => hull(anchor, head),
                None => anchor,
            };
            transcript.collect(range, &mut result);
        } else {
            frame.collect(self.from, head, self.unit, &mut result)?;
        }
        result.text.truncate(result.text.trim_end().len());
        (!result.text.is_empty()).then_some(result)
    }
}

struct Surface<'a> {
    buffer: &'a Buffer,
    surfaces: &'a Surfaces,
    owner: usize,
    area: Rect,
}

impl Surface<'_> {
    fn covered(&self, rect: Rect) -> bool {
        self.surfaces.covered(self.owner, rect)
    }

    fn row(&self, y: u16) -> PaintedRow {
        let mut row = PaintedRow::default();
        let mut x = self.area.left();
        while x < self.area.right() {
            let cell = self.buffer.cell((x, y));
            let width = cell.map_or(1, |cell| cell.cell_width().max(1));
            let rect = Rect::new(x, y, width, 1);
            let start = row.text.len();
            // Keep byte positions separate across obscured cells without borrowing their text.
            let visible = rect.right() <= self.area.right() && !self.covered(rect);
            row.text.push_str(if visible {
                cell.map_or(" ", Cell::symbol)
            } else {
                " "
            });
            row.glyphs.push((start..row.text.len(), rect, visible));
            x = rect.right();
        }
        row
    }

    fn collect(
        &self,
        from: Position,
        to: Position,
        unit: SelectUnit,
        out: &mut Resolved,
    ) -> Option<()> {
        let at = |at: Position| {
            let row = self.row(at.y);
            let (bytes, _, _) = row
                .glyphs
                .iter()
                .find(|(_, rect, visible)| *visible && rect.contains(at))?;
            let bytes = unit_bytes(&row.text, bytes.clone(), unit)?;
            Some((at.y, bytes.start)..(at.y, bytes.end))
        };
        let anchor = at(from)?;
        let span = at(to).map_or_else(|| anchor.clone(), |head| hull(anchor.clone(), head));
        for y in span.start.0..=span.end.0 {
            let row = self.row(y);
            let start = if y == span.start.0 { span.start.1 } else { 0 };
            let end = if y == span.end.0 {
                span.end.1
            } else {
                row.text.len()
            };
            if let Some(text) = row.text.get(start..end) {
                if y != span.start.0 {
                    out.text.push('\n');
                }
                out.text.push_str(text.trim_end());
            }
            for (bytes, rect, visible) in row.glyphs {
                if visible
                    && bytes.start < end
                    && start < bytes.end
                    && let Some(symbol) = row.text.get(bytes)
                {
                    out.push(rect, symbol);
                }
            }
        }
        Some(())
    }
}

#[derive(Default)]
struct PaintedRow {
    text: String,
    glyphs: Vec<(Range<usize>, Rect, bool)>,
}

fn matches_cells(buffer: &Buffer, rect: Rect, symbol: &str) -> bool {
    buffer
        .cell(rect.as_position())
        .is_some_and(|cell| cell.symbol() == symbol && cell.cell_width() == rect.width)
        && rect
            .positions()
            .skip(1)
            .all(|at| buffer.cell(at).is_some_and(|cell| cell.symbol() == " "))
}

fn glyphs(text: &str, x: u16, y: u16) -> impl Iterator<Item = (Range<usize>, Rect)> + '_ {
    text.grapheme_indices(true)
        .filter(|(_, symbol)| !symbol.contains(char::is_control))
        .map(|(start, symbol)| (start, symbol, symbol.cell_width()))
        .filter(|(_, _, width)| *width > 0)
        .scan(x, move |x, (start, symbol, width)| {
            let rect = Rect::new(*x, y, width, 1);
            *x = rect.right();
            Some((start..start + symbol.len(), rect))
        })
}

struct Transcript<'a> {
    pane: &'a PaneState,
    frame: &'a Surface<'a>,
}

impl Transcript<'_> {
    fn text_area(&self) -> Rect {
        let mut area = self.pane.area;
        area.height = area
            .height
            .min(u16::try_from(self.pane.on_screen.len()).unwrap_or(u16::MAX));
        area.intersection(self.frame.area)
    }

    fn y(&self, row: usize) -> Option<u16> {
        self.pane.on_screen.contains(&row).then(|| {
            self.pane
                .area
                .y
                .saturating_add(u16::try_from(row - self.pane.on_screen.start).unwrap_or(u16::MAX))
        })
    }

    /// Compare the entire visible row, including padding. An overlay can
    /// account for differences only in cells it owns.
    fn matches_row(&self, text: &str, y: u16) -> bool {
        let buffer = self.frame.buffer;
        let area = self.pane.area;
        let mut end = area.x;
        for (bytes, rect) in glyphs(text, area.x, y) {
            if rect.right() > area.right() {
                break;
            }
            if !self.frame.covered(rect)
                && !text
                    .get(bytes)
                    .is_some_and(|text| matches_cells(buffer, rect, text))
            {
                return false;
            }
            end = rect.right();
        }
        (end..area.right()).all(|x| {
            let blank = Rect::new(x, y, 1, 1);
            self.frame.covered(blank) || matches_cells(buffer, blank, " ")
        })
    }

    fn hit(&self, at: Position) -> Option<(usize, Range<usize>)> {
        let area = self.text_area();
        if !area.contains(at) || self.frame.covered(Rect::new(area.x, at.y, area.width, 1)) {
            return None;
        }
        let row = self.pane.on_screen.start + usize::from(at.y - self.pane.area.y);
        let (raw, joint) = self
            .pane
            .transcript
            .rows_in(&self.pane.parts, row..row + 1)
            .next()?;
        let raw = raw.to_string();
        if !self.matches_row(&raw, at.y) {
            return None;
        }
        let indent = joint.map_or(0, |joint| joint.indent);
        let bytes = glyphs(&raw, self.pane.area.x, at.y)
            .find(|(_, rect)| rect.contains(at))
            .map_or(raw.len()..raw.len(), |(bytes, _)| bytes);
        Some((
            row,
            bytes.start.saturating_sub(indent)..bytes.end.saturating_sub(indent),
        ))
    }

    fn line(&self, rows: Range<usize>) -> DrawnLine {
        let source = self.pane.transcript.rows_in(&self.pane.parts, rows.clone());
        join_rows(rows, source.map(|(row, joint)| (row.to_string(), joint)))
    }

    fn unit(&self, (row, local): (usize, Range<usize>), unit: SelectUnit) -> Option<Range<Point>> {
        let state = self.pane;
        if unit == SelectUnit::Block {
            let block = state.transcript.block_rows(&state.parts, row)?;
            return Some((block.start, 0)..(block.end, 0));
        }
        let line = self.line(state.transcript.logical_rows(&state.parts, row)?);
        let start = *line.starts.get(row - line.rows.start)?;
        if unit == SelectUnit::WordOrLink && local.is_empty() {
            return None;
        }
        let bytes = unit_bytes(&line.text, start + local.start..start + local.end, unit)?;
        Some((line.rows.start, bytes.start)..(line.rows.start, bytes.end))
    }

    fn collect(&self, span: Range<Point>, out: &mut Resolved) {
        let state = self.pane;
        let end_row = if span.end.1 == 0 {
            span.end.0
        } else if let Some(rows) = state.transcript.logical_rows(&state.parts, span.end.0) {
            rows.end
        } else {
            return;
        };
        let rows = span.start.0..end_row;
        let source = state.transcript.rows_in(&state.parts, rows.clone());
        let (mut line, mut byte, mut line_start) = (span.start.0, 0, out.text.len());
        for (row, (raw, joint)) in rows.zip(source) {
            let raw = raw.to_string();
            if joint.is_none() && row != span.start.0 {
                trim_line(&mut out.text, line_start);
                out.text.push('\n');
                (line, byte, line_start) = (row, 0, out.text.len());
            }
            let start = if line == span.start.0 {
                span.start.1
            } else {
                0
            };
            let end = if line == span.end.0 {
                span.end.1
            } else {
                usize::MAX
            };
            let (gap, content) = unwrapped_row(&raw, joint);
            push_bytes(&mut out.text, gap, byte, start..end);
            byte += gap.len();
            let indent = raw.len() - content.len();
            match self.y(row) {
                None => push_bytes(&mut out.text, content, byte, start..end),
                Some(y) if self.matches_row(&raw, y) => {
                    let x = state
                        .area
                        .x
                        .saturating_add(u16::try_from(indent).unwrap_or(u16::MAX));
                    for (bytes, rect) in glyphs(content, x, y) {
                        if byte + bytes.start < end
                            && start < byte + bytes.end
                            && rect.right() <= state.area.right()
                            && !self.frame.covered(rect)
                            && let Some(symbol) = content.get(bytes)
                        {
                            out.text.push_str(symbol);
                            out.push(rect, symbol);
                        }
                    }
                }
                _ => {}
            }
            byte += content.len();
        }
        trim_line(&mut out.text, line_start);
    }
}

fn trim_line(text: &mut String, start: usize) {
    if let Some(line) = text.get(start..) {
        text.truncate(start + line.trim_end().len());
    }
}

fn push_bytes(out: &mut String, text: &str, offset: usize, range: Range<usize>) {
    let start = range.start.saturating_sub(offset);
    let end = range.end.saturating_sub(offset).min(text.len());
    if let Some(text) = text.get(start..end) {
        out.push_str(text);
    }
}

fn unit_bytes(text: &str, bytes: Range<usize>, unit: SelectUnit) -> Option<Range<usize>> {
    match unit {
        SelectUnit::Char => Some(bytes),
        SelectUnit::WordOrLink => token_at(text, bytes.start),
        SelectUnit::Line | SelectUnit::Block => Some(0..text.len()),
    }
}

fn token_at(text: &str, at: usize) -> Option<Range<usize>> {
    let at = text.floor_char_boundary(at.min(text.len()));
    let (hit, glyph) = text
        .grapheme_indices(true)
        .find(|(i, g)| (*i..*i + g.len()).contains(&at))?;
    if glyph.trim().is_empty() {
        return None;
    }
    let before = text.get(..hit)?;
    let after = text.get(hit..)?;
    let left = before.rfind(char::is_whitespace).map_or(0, |i| {
        i + before
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(0, char::len_utf8)
    });
    let right = hit + after.find(char::is_whitespace).unwrap_or(after.len());
    let token = text.get(left..right)?;
    for (start, _) in token.char_indices() {
        let rest = token.get(start..)?;
        let scheme = ["https://", "http://", "file://"]
            .into_iter()
            .find(|prefix| rest.starts_with(prefix));
        if let Some(scheme) = scheme {
            let url = url_prefix(rest).trim_end_matches(['.', ',', ';', ':', '!', '?']);
            let range = left + start..left + start + url.len();
            if url.len() > scheme.len() && range.contains(&hit) {
                return Some(range);
            }
        }
    }
    let trim_left = token.trim_start_matches(path_delimiter);
    let path = trim_left
        .trim_end_matches(|c| path_delimiter(c) || matches!(c, '.' | ',' | ';' | '!' | '?'));
    let start = right - trim_left.len();
    let path_range = start..start + path.len();
    if path.contains('/')
        && path.chars().any(|c| c.is_alphanumeric())
        && !path.contains("://")
        && path_range.contains(&hit)
    {
        return Some(path_range);
    }

    fn word(g: &str) -> bool {
        g.starts_with(|c: char| c.is_alphanumeric() || c == '_')
    }
    let identifier = |g: &str| word(g) || g == "-";
    let run = |part: fn(&str) -> bool| {
        let start = before
            .grapheme_indices(true)
            .rev()
            .take_while(|(_, g)| part(g))
            .last()
            .map_or(hit, |(i, _)| i);
        let end = after
            .grapheme_indices(true)
            .take_while(|(_, g)| part(g))
            .last()
            .map_or(hit, |(i, g)| hit + i + g.len());
        start..end
    };
    if identifier(glyph) {
        let range = run(identifier);
        let raw = text.get(range.clone())?;
        let inner = raw.trim_start_matches('-');
        let start = range.end - inner.len();
        let range = start..start + inner.trim_end_matches('-').len();
        if range.contains(&hit) {
            return Some(range);
        }
    }
    Some(run(|g| !word(g) && !g.trim().is_empty()))
}

fn path_delimiter(c: char) -> bool {
    "()[]{}<>\"'`“”‘’«»〈〉《》【】「」『』".contains(c)
}

fn url_prefix(text: &str) -> &str {
    let mut closing = Vec::new();
    let mut end = text.len();
    for (i, c) in text.char_indices() {
        match c {
            '(' => closing.push((')', i)),
            '[' => closing.push((']', i)),
            '{' => closing.push(('}', i)),
            ')' | ']' | '}' if closing.last().is_some_and(|&(close, _)| close == c) => {
                closing.pop();
            }
            c if path_delimiter(c) || c.is_whitespace() => {
                end = i;
                break;
            }
            _ => {}
        }
    }
    let end = closing.first().map_or(end, |&(_, open)| open);
    text.get(..end).unwrap_or_default()
}

#[cfg(test)]
mod tests;
