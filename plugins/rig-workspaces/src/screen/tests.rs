use rig_tui::ratatui::buffer::Buffer;
use rig_tui::ratatui::layout::Rect;
use rig_tui::ratatui::style::{Color, Modifier};

use super::*;

#[test]
fn renders_cells_colors_attributes_and_cursor() {
    let mut emu = TerminalEmulator::new(40, 6);
    // Row 0: truecolor fg + indexed bg + bold + italic + underline
    // Row 1: inverse text
    // Cursor positioned at row 2, col 3 (1-based: 3;4H)
    emu.process(b"\x1b[1;3;4;38;2;12;34;56;48;5;200mHi\x1b[0m\r\n\x1b[7mRev\x1b[0m\x1b[3;4H");

    let area = Rect::new(0, 0, 40, 6);
    let mut buf = Buffer::empty(area);
    emu.render(area, &mut buf);

    let cell_h = buf.cell((0, 0));
    assert_eq!(
        cell_h.map(rig_tui::ratatui::buffer::Cell::symbol),
        Some("H")
    );
    let style_h = cell_h
        .map(rig_tui::ratatui::buffer::Cell::style)
        .unwrap_or_default();
    assert_eq!(style_h.fg, Some(Color::Rgb(12, 34, 56)));
    assert_eq!(style_h.bg, Some(Color::Indexed(200)));
    assert!(style_h.add_modifier.contains(Modifier::BOLD));
    assert!(style_h.add_modifier.contains(Modifier::ITALIC));
    assert!(style_h.add_modifier.contains(Modifier::UNDERLINED));

    let cell_r = buf.cell((0, 1));
    assert_eq!(
        cell_r.map(rig_tui::ratatui::buffer::Cell::symbol),
        Some("R")
    );
    assert!(
        cell_r
            .map(|c| c.style().add_modifier.contains(Modifier::REVERSED))
            .unwrap_or(false)
    );

    // Cursor cell at (x=3, y=2) is visually highlighted with REVERSED.
    let cursor_cell = buf.cell((3, 2));
    assert!(
        cursor_cell
            .map(|c| c.style().add_modifier.contains(Modifier::REVERSED))
            .unwrap_or(false)
    );
}

#[test]
fn hidden_cursor_is_not_highlighted_and_modes_track_escape_sequences() {
    let mut emu = TerminalEmulator::new(20, 4);
    assert!(!emu.input_modes().application_cursor);
    assert!(!emu.input_modes().bracketed_paste);

    // Enable application cursor (?1h), bracketed paste (?2004h), and hide cursor (?25l).
    emu.process(b"\x1b[?1h\x1b[?2004h\x1b[?25lhello");
    assert!(emu.input_modes().application_cursor);
    assert!(emu.input_modes().bracketed_paste);

    let area = Rect::new(0, 0, 20, 4);
    let mut buf = Buffer::empty(area);
    emu.render(area, &mut buf);
    let at_cursor = buf.cell((5, 0));
    assert!(
        !at_cursor
            .map(|c| c.style().add_modifier.contains(Modifier::REVERSED))
            .unwrap_or(true)
    );
}
