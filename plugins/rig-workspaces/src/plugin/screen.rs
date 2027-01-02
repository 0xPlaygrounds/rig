//! Terminal emulation via `vt100` and rendering into a `ratatui` buffer.

use std::num::NonZeroU16;

use rig_tui::ratatui::buffer::Buffer;
use rig_tui::ratatui::layout::Rect;
use rig_tui::ratatui::style::{Color, Modifier, Style};

use crate::plugin::keys::InputModes;

#[cfg(test)]
mod tests;

/// In-memory VT100/xterm terminal emulator with zero scrollback (bounded
/// memory) that draws into a `ratatui` [`Buffer`].
pub struct TerminalEmulator {
    parser: vt100::Parser,
    has_output: bool,
}

impl TerminalEmulator {
    /// Creates a terminal emulator sized to `cols` x `rows` (clamped to at least 1x1).
    pub fn new(cols: u16, rows: u16) -> Self {
        let nz_rows = NonZeroU16::new(rows).unwrap_or(NonZeroU16::MIN);
        let nz_cols = NonZeroU16::new(cols).unwrap_or(NonZeroU16::MIN);
        Self {
            parser: vt100::Parser::new(nz_rows, nz_cols, 0),
            has_output: false,
        }
    }

    /// Current `(cols, rows)` dimensions.
    pub fn size(&self) -> (u16, u16) {
        let (rows, cols) = self.parser.screen().size();
        (cols.get(), rows.get())
    }

    /// Feeds raw PTY output bytes into the emulator.
    pub fn process(&mut self, bytes: &[u8]) {
        self.has_output |= !bytes.is_empty();
        self.parser.process(bytes);
    }

    pub(super) fn text(&self) -> String {
        self.parser.screen().contents()
    }

    // A program that clears its screen has still taken ownership of it.
    pub(super) fn has_output(&self) -> bool {
        self.has_output
    }

    /// Resizes the emulator when `(cols, rows)` changed and both are non-zero.
    /// Returns `true` if the size actually changed.
    pub fn resize(&mut self, cols: u16, rows: u16) -> bool {
        let (Some(nz_cols), Some(nz_rows)) = (NonZeroU16::new(cols), NonZeroU16::new(rows)) else {
            return false;
        };
        if self.size() == (cols, rows) {
            return false;
        }
        self.parser.set_size(nz_rows, nz_cols);
        true
    }

    /// Current terminal input modes (application cursor and bracketed paste).
    pub fn input_modes(&self) -> InputModes {
        let screen = self.parser.screen();
        InputModes {
            application_cursor: screen.application_cursor(),
            bracketed_paste: screen.bracketed_paste(),
        }
    }

    /// Draws the emulated screen cells, colors, attributes, and cursor into
    /// `area` of `buf`.
    pub fn render(&self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let screen = self.parser.screen();
        let (cols, rows) = self.size();

        let width = area
            .width
            .min(cols)
            .min(buf.area.right().saturating_sub(area.x));
        for row in 0..area.height.min(rows) {
            for col in 0..width {
                let Some(cell) = screen.cell(row, col) else {
                    continue;
                };
                let x = area.x.saturating_add(col);
                let y = area.y.saturating_add(row);
                let Some(slot) = buf.cell_mut((x, y)) else {
                    continue;
                };
                slot.reset();
                if cell.is_wide_continuation() {
                    continue;
                }
                if cell.has_contents() && !(cell.is_wide() && col + 1 == width) {
                    slot.set_symbol(cell.contents());
                }
                slot.set_style(cell_style(cell));
            }
        }

        if !screen.hide_cursor() {
            let (cur_row, cur_col) = screen.cursor_position();
            // Pending autowrap puts the logical cursor one past the margin.
            // Ratatui paints both columns of a wide glyph from its leading cell.
            let mut cur_col = cur_col.min(cols - 1);
            if screen
                .cell(cur_row, cur_col)
                .is_some_and(vt100::Cell::is_wide_continuation)
            {
                cur_col = cur_col.saturating_sub(1);
            }
            if cur_row < area.height && cur_col < width {
                let x = area.x.saturating_add(cur_col);
                let y = area.y.saturating_add(cur_row);
                if let Some(slot) = buf.cell_mut((x, y)) {
                    let style = slot.style();
                    let next = if style.add_modifier.contains(Modifier::REVERSED) {
                        style.remove_modifier(Modifier::REVERSED)
                    } else {
                        style.add_modifier(Modifier::REVERSED)
                    };
                    slot.set_style(next);
                }
            }
        }
    }
}

fn map_color(color: vt100::Color) -> Color {
    match color {
        vt100::Color::Default => Color::Reset,
        vt100::Color::Idx(idx) => Color::Indexed(idx),
        vt100::Color::Rgb(r, g, b) => Color::Rgb(r, g, b),
    }
}

fn cell_style(cell: &vt100::Cell) -> Style {
    let mut style = Style::new()
        .fg(map_color(cell.fgcolor()))
        .bg(map_color(cell.bgcolor()));
    if cell.bold() {
        style = style.add_modifier(Modifier::BOLD);
    }
    if cell.dim() {
        style = style.add_modifier(Modifier::DIM);
    }
    if cell.italic() {
        style = style.add_modifier(Modifier::ITALIC);
    }
    if cell.underline() {
        style = style.add_modifier(Modifier::UNDERLINED);
    }
    if cell.inverse() {
        style = style.add_modifier(Modifier::REVERSED);
    }
    style
}
