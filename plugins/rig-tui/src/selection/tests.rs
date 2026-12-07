use super::{Drag, Selection};
use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};
use ratatui::style::Style;

#[test]
fn mark_clamps_out_of_bounds_rows_to_buffer_area() {
    let mut buf = Buffer::empty(Rect::new(0, 2, 5, 2));
    buf.set_string(0, 2, "abc", Style::default());
    buf.set_string(0, 3, "def", Style::default());
    let mark = |buf: &mut Buffer, (x0, y0), (x1, y1)| {
        let from = Position::new(x0, y0);
        let to = Position::new(x1, y1);
        Selection {
            from,
            to,
            phase: Drag::Dragging,
        }
        .mark(buf)
    };
    assert_eq!(mark(&mut buf, (0, 0), (4, 10)), "abc\ndef");
    assert_eq!(mark(&mut buf, (0, 6), (4, 9)), "");
}
